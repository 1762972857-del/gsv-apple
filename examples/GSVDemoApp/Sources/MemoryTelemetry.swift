import Darwin
import Foundation
import GSVKit

struct MemorySnapshot: Sendable, Equatable {
    let physicalFootprintBytes: UInt64
    let availableHeadroomBytes: UInt64

    var physicalFootprintMiB: Double {
        Double(physicalFootprintBytes) / (1024.0 * 1024.0)
    }

    var availableHeadroomMiB: Double {
        Double(availableHeadroomBytes) / (1024.0 * 1024.0)
    }
}

enum MemoryTelemetry {
    // Mach TASK_VM_INFO phys_footprint matches iOS Jetsam accounting (unlike resident_size).
    static func physicalFootprintBytes() -> UInt64 {
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size
        )
        let status = withUnsafeMutablePointer(to: &info) { infoPtr in
            infoPtr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { rawPtr in
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), rawPtr, &count)
            }
        }
        guard status == KERN_SUCCESS else { return 0 }
        return info.phys_footprint
    }

    static func capture(using monitor: MemoryPressureMonitor) -> MemorySnapshot {
        MemorySnapshot(
            physicalFootprintBytes: physicalFootprintBytes(),
            availableHeadroomBytes: monitor.availableMemoryBytes()
        )
    }
}
