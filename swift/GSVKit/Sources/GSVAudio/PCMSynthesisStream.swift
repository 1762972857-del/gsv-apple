import Foundation
import GSVRuntime

public final class PCMSynthesisStream<Pipeline: ModelFamilyPipeline>: @unchecked Sendable {
    public let worker: SerialSynthesisWorker<Pipeline>

    public var sampleRate: Int {
        worker.pipeline.manifest.audio.sampleRate
    }

    public init(worker: SerialSynthesisWorker<Pipeline>) {
        self.worker = worker
    }

    public func stream(
        text: String,
        voiceName: String? = nil,
        seed: UInt64? = nil,
        noiseSeed: UInt64? = nil,
        utteranceID: UUID = UUID(),
        maxBufferedChunks: Int = 4,
        cancellationToken: GSVCancellationToken = GSVCancellationToken()
    ) -> AsyncThrowingStream<AudioChunk, Error> {
        let channel = BoundedChunkChannel(
            capacity: max(1, maxBufferedChunks),
            cancellationToken: cancellationToken
        )

        worker.enqueueSynthesis(
            text: text,
            voiceName: voiceName,
            utteranceID: utteranceID,
            seed: seed,
            noiseSeed: noiseSeed,
            cancellationToken: cancellationToken,
            onChunkReady: { chunk in
                try channel.push(chunk)
            },
            completion: { result in
                channel.finish(result)
            }
        )

        let consumerHandle = StreamConsumerHandle(channel: channel)

        return AsyncThrowingStream {
            try await consumerHandle.next()
        }
    }
}

private final class StreamConsumerHandle: Sendable {
    private let channel: BoundedChunkChannel

    init(channel: BoundedChunkChannel) {
        self.channel = channel
    }

    func next() async throws -> AudioChunk? {
        try await channel.next()
    }

    deinit {
        channel.cancelFromConsumerIfUnfinished()
    }
}

// Bridges synchronous producer threads (`inferenceQueue`) to async Swift concurrency consumers
// without blocking the Swift cooperative pool or dropping chunks under backpressure.
private final class BoundedChunkChannel: @unchecked Sendable {
    private let capacity: Int
    private let cancellationToken: GSVCancellationToken
    private let condition = NSCondition()

    private var buffer: [AudioChunk] = []
    private var headIndex: Int = 0
    private var waitingConsumer: CheckedContinuation<AudioChunk?, Error>?
    private var producerFinished: Bool = false
    private var terminalError: Error?
    private var closedByConsumer: Bool = false
    private var cancellationObserverID: UUID?

    init(capacity: Int, cancellationToken: GSVCancellationToken) {
        self.capacity = max(1, capacity)
        self.cancellationToken = cancellationToken
        self.buffer.reserveCapacity(self.capacity)

        let observerID = cancellationToken.addCancellationHandler { [weak self] in
            self?.handleExternalCancellation()
        }
        condition.lock()
        if producerFinished || closedByConsumer {
            condition.unlock()
            cancellationToken.removeCancellationHandler(observerID)
        } else {
            cancellationObserverID = observerID
            condition.unlock()
        }
    }

    deinit {
        if let observerID = cancellationObserverID {
            cancellationToken.removeCancellationHandler(observerID)
        }
    }

    func push(_ chunk: AudioChunk) throws {
        var consumerToResume: CheckedContinuation<AudioChunk?, Error>?

        condition.lock()
        while !closedByConsumer && !cancellationToken.isCancelled && waitingConsumer == nil && (buffer.count - headIndex) >= capacity {
            condition.wait()
        }
        if closedByConsumer || cancellationToken.isCancelled {
            condition.unlock()
            throw GSVError.cancelled
        }
        if let consumer = waitingConsumer {
            waitingConsumer = nil
            consumerToResume = consumer
        } else {
            buffer.append(chunk)
        }
        condition.unlock()

        consumerToResume?.resume(returning: chunk)
    }

    func finish(_ result: Result<SynthesisResult, Error>) {
        var consumerToResume: CheckedContinuation<AudioChunk?, Error>?
        var resumeResult: Result<AudioChunk?, Error>?

        condition.lock()
        producerFinished = true
        if case .failure(let error) = result, terminalError == nil {
            terminalError = error
        }

        if let consumer = waitingConsumer {
            waitingConsumer = nil
            consumerToResume = consumer
            if closedByConsumer || cancellationToken.isCancelled {
                resumeResult = .failure(GSVError.cancelled)
            } else if headIndex < buffer.count {
                resumeResult = .success(popFirstLocked())
            } else if let error = terminalError {
                resumeResult = .failure(error)
            } else {
                resumeResult = .success(nil)
            }
        }
        condition.broadcast()
        condition.unlock()

        if let consumerToResume, let resumeResult {
            consumerToResume.resume(with: resumeResult)
        }
        removeCancellationObserver()
    }

    func next() async throws -> AudioChunk? {
        if Task.isCancelled {
            cancelFromConsumer()
            throw GSVError.cancelled
        }

        return try await withTaskCancellationHandler {
            try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<AudioChunk?, Error>) in
                enum NextAction {
                    case yield(AudioChunk)
                    case finish
                    case fail(Error)
                    case park
                }

                var shouldCancelToken = false
                let action: NextAction

                condition.lock()
                if closedByConsumer || cancellationToken.isCancelled {
                    action = .fail(GSVError.cancelled)
                } else if headIndex < buffer.count {
                    let chunk = popFirstLocked()
                    condition.broadcast()
                    action = .yield(chunk)
                } else if producerFinished {
                    if let error = terminalError {
                        action = .fail(error)
                    } else {
                        action = .finish
                    }
                } else if Task.isCancelled {
                    closedByConsumer = true
                    buffer.removeAll(keepingCapacity: false)
                    headIndex = 0
                    condition.broadcast()
                    shouldCancelToken = true
                    action = .fail(GSVError.cancelled)
                } else {
                    waitingConsumer = continuation
                    action = .park
                }
                condition.unlock()

                if shouldCancelToken {
                    cancellationToken.cancel()
                    removeCancellationObserver()
                }

                switch action {
                case .yield(let chunk):
                    continuation.resume(returning: chunk)
                case .finish:
                    continuation.resume(returning: nil)
                case .fail(let error):
                    continuation.resume(throwing: error)
                case .park:
                    break
                }
            }
        } onCancel: {
            self.cancelFromConsumer()
        }
    }

    func cancelFromConsumerIfUnfinished() {
        let shouldCancel: Bool
        let consumerToResume: CheckedContinuation<AudioChunk?, Error>?

        condition.lock()
        if producerFinished && headIndex >= buffer.count {
            shouldCancel = false
            consumerToResume = nil
        } else {
            shouldCancel = true
            closedByConsumer = true
            buffer.removeAll(keepingCapacity: false)
            headIndex = 0
            consumerToResume = waitingConsumer
            waitingConsumer = nil
            condition.broadcast()
        }
        condition.unlock()

        if shouldCancel {
            consumerToResume?.resume(throwing: GSVError.cancelled)
            cancellationToken.cancel()
            removeCancellationObserver()
        }
    }

    func cancelFromConsumer() {
        let consumerToResume: CheckedContinuation<AudioChunk?, Error>?

        condition.lock()
        closedByConsumer = true
        buffer.removeAll(keepingCapacity: false)
        headIndex = 0
        consumerToResume = waitingConsumer
        waitingConsumer = nil
        condition.broadcast()
        condition.unlock()

        consumerToResume?.resume(throwing: GSVError.cancelled)
        cancellationToken.cancel()
        removeCancellationObserver()
    }

    private func handleExternalCancellation() {
        let consumerToResume: CheckedContinuation<AudioChunk?, Error>?

        condition.lock()
        if terminalError == nil {
            terminalError = GSVError.cancelled
        }
        buffer.removeAll(keepingCapacity: false)
        headIndex = 0
        consumerToResume = waitingConsumer
        waitingConsumer = nil
        condition.broadcast()
        condition.unlock()

        consumerToResume?.resume(throwing: GSVError.cancelled)
    }

    private func popFirstLocked() -> AudioChunk {
        let chunk = buffer[headIndex]
        headIndex += 1
        if headIndex == buffer.count {
            buffer.removeAll(keepingCapacity: true)
            headIndex = 0
        } else if headIndex >= 32 && headIndex * 2 >= buffer.count {
            buffer.removeFirst(headIndex)
            headIndex = 0
        }
        return chunk
    }

    private func removeCancellationObserver() {
        let observerID: UUID?
        condition.lock()
        observerID = cancellationObserverID
        cancellationObserverID = nil
        condition.unlock()
        if let observerID {
            cancellationToken.removeCancellationHandler(observerID)
        }
    }
}
