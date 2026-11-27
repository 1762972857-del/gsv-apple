import Foundation
import GSVFrontendJA
import GSVRuntime
import XCTest

private final class StubLabelProvider: FullContextLabelProvider, @unchecked Sendable {
    private let table: [String: [String]]

    init(_ table: [String: [String]]) {
        self.table = table
    }

    func extractFullContextLabels(for text: String) throws -> [String] {
        guard let labels = table[text] else {
            throw GSVFrontendJAError.extractionFailed("Unexpected stub chunk: \(text)")
        }
        return labels
    }
}

final class GSVFrontendJATests: XCTestCase {
    private static let weatherLabels: [String] = [
        "xx^xx-sil+ky=o/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:02+xx_xx/E:xx_xx!xx_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:3_1%0_xx_xx/H:xx_xx/I:xx-xx@xx+xx&xx-xx|xx+xx/J:4_14/K:1+4-14",
        "xx^sil-ky+o=o/A:0+1+3/B:xx-xx_xx/C:02_xx+xx/D:24+xx_xx/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_4|1_14/G:3_3%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "sil^ky-o+o=w/A:0+1+3/B:xx-xx_xx/C:02_xx+xx/D:24+xx_xx/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_4|1_14/G:3_3%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "ky^o-o+w=a/A:1+2+2/B:xx-xx_xx/C:02_xx+xx/D:24+xx_xx/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_4|1_14/G:3_3%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "o^o-w+a=t/A:2+3+1/B:02-xx_xx/C:24_xx+xx/D:06+xx_xx/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_4|1_14/G:3_3%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "o^w-a+t=o/A:2+3+1/B:02-xx_xx/C:24_xx+xx/D:06+xx_xx/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_4|1_14/G:3_3%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "w^a-t+o=t/A:-2+1+3/B:24-xx_xx/C:06_xx+xx/D:01+7_2/E:3_1!0_xx-1/F:3_3#0_xx@2_3|4_11/G:2_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "a^t-o+t=e/A:-2+1+3/B:24-xx_xx/C:06_xx+xx/D:01+7_2/E:3_1!0_xx-1/F:3_3#0_xx@2_3|4_11/G:2_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "t^o-t+e=m/A:-1+2+2/B:24-xx_xx/C:06_xx+xx/D:01+7_2/E:3_1!0_xx-1/F:3_3#0_xx@2_3|4_11/G:2_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "o^t-e+m=o/A:-1+2+2/B:24-xx_xx/C:06_xx+xx/D:01+7_2/E:3_1!0_xx-1/F:3_3#0_xx@2_3|4_11/G:2_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "t^e-m+o=y/A:0+3+1/B:24-xx_xx/C:06_xx+xx/D:01+7_2/E:3_1!0_xx-1/F:3_3#0_xx@2_3|4_11/G:2_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "e^m-o+y=o/A:0+3+1/B:24-xx_xx/C:06_xx+xx/D:01+7_2/E:3_1!0_xx-1/F:3_3#0_xx@2_3|4_11/G:2_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "m^o-y+o=i/A:0+1+2/B:06-xx_xx/C:01_7+2/D:02+xx_xx/E:3_3!0_xx-1/F:2_1#0_xx@3_2|7_8/G:6_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "o^y-o+i=t/A:0+1+2/B:06-xx_xx/C:01_7+2/D:02+xx_xx/E:3_3!0_xx-1/F:2_1#0_xx@3_2|7_8/G:6_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "y^o-i+t=e/A:1+2+1/B:06-xx_xx/C:01_7+2/D:02+xx_xx/E:3_3!0_xx-1/F:2_1#0_xx@3_2|7_8/G:6_1%0_xx_1/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "o^i-t+e=N/A:0+1+6/B:01-7_2/C:02_xx+xx/D:10+7_2/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "i^t-e+N=k/A:0+1+6/B:01-7_2/C:02_xx+xx/D:10+7_2/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "t^e-N+k=i/A:1+2+5/B:01-7_2/C:02_xx+xx/D:10+7_2/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "e^N-k+i=d/A:2+3+4/B:01-7_2/C:02_xx+xx/D:10+7_2/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "N^k-i+d=e/A:2+3+4/B:01-7_2/C:02_xx+xx/D:10+7_2/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "k^i-d+e=s/A:3+4+3/B:02-xx_xx/C:10_7+2/D:14+xx_xx/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "i^d-e+s=U/A:3+4+3/B:02-xx_xx/C:10_7+2/D:14+xx_xx/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "d^e-s+U=n/A:4+5+2/B:02-xx_xx/C:10_7+2/D:14+xx_xx/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "e^s-U+n=e/A:4+5+2/B:02-xx_xx/C:10_7+2/D:14+xx_xx/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "s^U-n+e=sil/A:5+6+1/B:10-7_2/C:14_xx+xx/D:xx+xx_xx/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "U^n-e+sil=xx/A:5+6+1/B:10-7_2/C:14_xx+xx/D:xx+xx_xx/E:2_1!0_xx-1/F:6_1#0_xx@4_1|9_6/G:xx_xx%xx_xx_xx/H:xx_xx/I:4-14@1+1&1-4|1+14/J:xx_xx/K:1+4-14",
        "n^e-sil+xx=xx/A:xx+xx+xx/B:14-xx_xx/C:xx_xx+xx/D:xx+xx_xx/E:6_1!0_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:xx_xx%xx_xx_xx/H:4_14/I:xx-xx@xx+xx&xx-xx|xx+xx/J:xx_xx/K:1+4-14",
    ]

    private static let weatherExpectedIDs: [Int32] = [
        223, 229, 323, 229, 316, 96, 86, 252, 229, 322, 252, 129, 225, 229, 86,
        318, 229, 323, 160, 86, 252, 129, 323, 64, 222, 160, 127, 129, 250, 254,
        227, 129, 3,
    ]

    private static let shortALabels: [String] = [
        "xx^xx-sil+a=sil/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:1_1%0_xx_xx/H:xx_xx/I:xx-xx@xx+xx&xx-xx|xx+xx/J:1_1/K:1+1-1",
        "xx^sil-a+sil=xx/A:0+1+1/B:xx-xx_xx/C:09_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:1_1#0_xx@1_1|1_1/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-1@1+1&1-1|1+1/J:xx_xx/K:1+1-1",
        "sil^a-sil+xx=xx/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:xx+xx_xx/E:1_1!0_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:xx_xx%xx_xx_xx/H:1_1/I:xx-xx@xx+xx&xx-xx|xx+xx/J:xx_xx/K:1+1-1",
    ]

    private static let pctChunk1Labels: [String] = [
        "xx^xx-sil+s=e/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:03+xx_xx/E:xx_xx!xx_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:7_4%0_xx_xx/H:xx_xx/I:xx-xx@xx+xx&xx-xx|xx+xx/J:3_13/K:1+3-13",
        "xx^sil-s+e=e/A:-3+1+7/B:xx-xx_xx/C:03_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "sil^s-e+e=k/A:-3+1+7/B:xx-xx_xx/C:03_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "s^e-e+k=o/A:-2+2+6/B:xx-xx_xx/C:03_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "e^e-k+o=o/A:-1+3+5/B:xx-xx_xx/C:03_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "e^k-o+o=r/A:-1+3+5/B:xx-xx_xx/C:03_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "k^o-o+r=i/A:0+4+4/B:xx-xx_xx/C:03_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "o^o-r+i=ts/A:1+5+3/B:03-xx_xx/C:15_xx+xx/D:24+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "o^r-i+ts=u/A:1+5+3/B:03-xx_xx/C:15_xx+xx/D:24+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "r^i-ts+u=w/A:2+6+2/B:03-xx_xx/C:15_xx+xx/D:24+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "i^ts-u+w=a/A:2+6+2/B:03-xx_xx/C:15_xx+xx/D:24+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "ts^u-w+a=ky/A:3+7+1/B:15-xx_xx/C:24_xx+xx/D:05+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "u^w-a+ky=u/A:3+7+1/B:15-xx_xx/C:24_xx+xx/D:05+xx_xx/E:xx_xx!xx_xx-xx/F:7_4#0_xx@1_3|1_13/G:4_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "w^a-ky+u=u/A:0+1+4/B:24-xx_xx/C:05_xx+xx/D:05+xx_xx/E:7_4!0_xx-1/F:4_1#0_xx@2_2|8_6/G:2_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "a^ky-u+u=j/A:0+1+4/B:24-xx_xx/C:05_xx+xx/D:05+xx_xx/E:7_4!0_xx-1/F:4_1#0_xx@2_2|8_6/G:2_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "ky^u-u+j=u/A:1+2+3/B:24-xx_xx/C:05_xx+xx/D:05+xx_xx/E:7_4!0_xx-1/F:4_1#0_xx@2_2|8_6/G:2_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "u^u-j+u=u/A:2+3+2/B:05-xx_xx/C:05_xx+xx/D:05+xx_xx/E:7_4!0_xx-1/F:4_1#0_xx@2_2|8_6/G:2_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "u^j-u+u=ky/A:2+3+2/B:05-xx_xx/C:05_xx+xx/D:05+xx_xx/E:7_4!0_xx-1/F:4_1#0_xx@2_2|8_6/G:2_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "j^u-u+ky=u/A:3+4+1/B:05-xx_xx/C:05_xx+xx/D:05+xx_xx/E:7_4!0_xx-1/F:4_1#0_xx@2_2|8_6/G:2_1%0_xx_1/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "u^u-ky+u=u/A:0+1+2/B:05-xx_xx/C:05_xx+xx/D:xx+xx_xx/E:4_1!0_xx-1/F:2_1#0_xx@3_1|12_2/G:xx_xx%xx_xx_xx/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "u^ky-u+u=sil/A:0+1+2/B:05-xx_xx/C:05_xx+xx/D:xx+xx_xx/E:4_1!0_xx-1/F:2_1#0_xx@3_1|12_2/G:xx_xx%xx_xx_xx/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "ky^u-u+sil=xx/A:1+2+1/B:05-xx_xx/C:05_xx+xx/D:xx+xx_xx/E:4_1!0_xx-1/F:2_1#0_xx@3_1|12_2/G:xx_xx%xx_xx_xx/H:xx_xx/I:3-13@1+1&1-3|1+13/J:xx_xx/K:1+3-13",
        "u^u-sil+xx=xx/A:xx+xx+xx/B:05-xx_xx/C:xx_xx+xx/D:xx+xx_xx/E:2_1!0_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:xx_xx%xx_xx_xx/H:3_13/I:xx-xx@xx+xx&xx-xx|xx+xx/J:xx_xx/K:1+3-13",
    ]

    private static let pctChunk2Labels: [String] = [
        "xx^xx-sil+ky=u/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:05+xx_xx/E:xx_xx!xx_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:7_5%0_xx_xx/H:xx_xx/I:xx-xx@xx+xx&xx-xx|xx+xx/J:1_7/K:1+1-7",
        "xx^sil-ky+u=u/A:-4+1+7/B:xx-xx_xx/C:05_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "sil^ky-u+u=p/A:-4+1+7/B:xx-xx_xx/C:05_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "ky^u-u+p=a/A:-3+2+6/B:xx-xx_xx/C:05_xx+xx/D:15+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "u^u-p+a=a/A:-2+3+5/B:05-xx_xx/C:15_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "u^p-a+a=s/A:-2+3+5/B:05-xx_xx/C:15_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "p^a-a+s=e/A:-1+4+4/B:05-xx_xx/C:15_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "a^a-s+e=N/A:0+5+3/B:05-xx_xx/C:15_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "a^s-e+N=t/A:0+5+3/B:05-xx_xx/C:15_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "s^e-N+t=o/A:1+6+2/B:05-xx_xx/C:15_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "e^N-t+o=sil/A:2+7+1/B:05-xx_xx/C:15_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "N^t-o+sil=xx/A:2+7+1/B:05-xx_xx/C:15_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:7_5#0_xx@1_1|1_7/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-7@1+1&1-1|1+7/J:xx_xx/K:1+1-7",
        "t^o-sil+xx=xx/A:xx+xx+xx/B:15-xx_xx/C:xx_xx+xx/D:xx+xx_xx/E:7_5!0_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:xx_xx%xx_xx_xx/H:1_7/I:xx-xx@xx+xx&xx-xx|xx+xx/J:xx_xx/K:1+1-7",
    ]

    private static let pctChunk3Labels: [String] = [
        "xx^xx-sil+ch=o/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:06+xx_xx/E:xx_xx!xx_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:3_1%0_xx_xx/H:xx_xx/I:xx-xx@xx+xx&xx-xx|xx+xx/J:2_6/K:1+2-6",
        "xx^sil-ch+o=cl/A:0+1+3/B:xx-xx_xx/C:06_xx+xx/D:20+1_1/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_2|1_6/G:3_1%0_xx_1/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "sil^ch-o+cl=t/A:0+1+3/B:xx-xx_xx/C:06_xx+xx/D:20+1_1/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_2|1_6/G:3_1%0_xx_1/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "ch^o-cl+t=o/A:1+2+2/B:xx-xx_xx/C:06_xx+xx/D:20+1_1/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_2|1_6/G:3_1%0_xx_1/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "o^cl-t+o=m/A:2+3+1/B:xx-xx_xx/C:06_xx+xx/D:20+1_1/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_2|1_6/G:3_1%0_xx_1/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "cl^t-o+m=a/A:2+3+1/B:xx-xx_xx/C:06_xx+xx/D:20+1_1/E:xx_xx!xx_xx-xx/F:3_1#0_xx@1_2|1_6/G:3_1%0_xx_1/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "t^o-m+a=cl/A:0+1+3/B:06-xx_xx/C:20_1+1/D:12+xx_xx/E:3_1!0_xx-1/F:3_1#0_xx@2_1|4_3/G:xx_xx%xx_xx_xx/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "o^m-a+cl=t/A:0+1+3/B:06-xx_xx/C:20_1+1/D:12+xx_xx/E:3_1!0_xx-1/F:3_1#0_xx@2_1|4_3/G:xx_xx%xx_xx_xx/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "m^a-cl+t=e/A:1+2+2/B:06-xx_xx/C:20_1+1/D:12+xx_xx/E:3_1!0_xx-1/F:3_1#0_xx@2_1|4_3/G:xx_xx%xx_xx_xx/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "a^cl-t+e=sil/A:2+3+1/B:20-1_1/C:12_xx+xx/D:xx+xx_xx/E:3_1!0_xx-1/F:3_1#0_xx@2_1|4_3/G:xx_xx%xx_xx_xx/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "cl^t-e+sil=xx/A:2+3+1/B:20-1_1/C:12_xx+xx/D:xx+xx_xx/E:3_1!0_xx-1/F:3_1#0_xx@2_1|4_3/G:xx_xx%xx_xx_xx/H:xx_xx/I:2-6@1+1&1-2|1+6/J:xx_xx/K:1+2-6",
        "t^e-sil+xx=xx/A:xx+xx+xx/B:12-xx_xx/C:xx_xx+xx/D:xx+xx_xx/E:3_1!0_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:xx_xx%xx_xx_xx/H:2_6/I:xx-xx@xx+xx&xx-xx|xx+xx/J:xx_xx/K:1+2-6",
    ]

    private static let pctExpectedIDs: [Int32] = [
        250, 129, 322, 129, 222, 229, 229, 323, 248, 160, 253, 254, 316, 96, 86,
        223, 254, 323, 254, 221, 254, 254, 86, 223, 254, 323, 254, 3, 223, 254,
        322, 254, 245, 96, 96, 250, 129, 323, 64, 252, 229, 4, 86, 125, 229, 323,
        126, 252, 229, 86, 225, 96, 323, 126, 252, 129, 0,
    ]

    func testSymbolsV2Contract() {
        XCTAssertEqual(GSVSymbolsV2.orderedSymbols.count, 732)
        XCTAssertEqual(GSVSymbolsV2.symbolToID.count, 732)
        XCTAssertEqual(GSVSymbolsV2.symbolToID["UNK"], 86)
        XCTAssertEqual(GSVSymbolsV2.symbolToID["_"], 95)
        XCTAssertEqual(GSVSymbolsV2.symbolToID["["], 322)
        XCTAssertEqual(GSVSymbolsV2.symbolToID["]"], 323)
        XCTAssertNil(GSVSymbolsV2.symbolToID["#"])

        let mapped = GSVSymbolsV2.mapSymbols(["#", "[", "]", "\u{3000}", "_"])
        XCTAssertEqual(mapped.symbols, ["UNK", "[", "]", "UNK", "_"])
        XCTAssertEqual(mapped.ids, [86, 322, 323, 86, 95])
    }

    func testASCIIAcronymPrepass() {
        let preprocessor = JapaneseTextPreprocessor()
        let input = "AIとGPTを使って32000HzのCoreML推論をiOSとWi-Fi経由のAPIでJSON取得する。"
        let expected = "エーアイとジーピーティーを使って32000ヘルツのコアエムエル推論をアイオーエスとワイファイ経由のエーピーアイでジェイソン取得する。"
        XCTAssertTrue(preprocessor.containsHalfWidthASCII(input))
        let rewritten = preprocessor.applyASCIIAcronymPrepass(input)
        XCTAssertEqual(rewritten, expected)
        XCTAssertFalse(preprocessor.containsHalfWidthASCII(rewritten))

        XCTAssertEqual(
            preprocessor.applyASCIIAcronymPrepass("GPUとANEとCore ML、HTTPSとHTTP、16kHz、XYZ"),
            "ジーピーユーとエーエヌイーとコアエムエル、エイチティーティーピーエスとエイチティーティーピー、16キロヘルツ、エックスワイゼット"
        )
        // Word-boundary guard: "OK" inside "BOOK" must not match "OK".
        XCTAssertEqual(
            preprocessor.applyASCIIAcronymPrepass("BOOK"),
            "ビーオーオーケイ"
        )
    }

    func testPreprocessorCut0AndPrompt() {
        let preprocessor = JapaneseTextPreprocessor()

        // Short opening clause (<4 scalars) gets U+3002 prefix and trailing U+3002.
        XCTAssertEqual(preprocessor.preprocessSegments("はい"), ["\u{3002}はい\u{3002}"])
        XCTAssertEqual(preprocessor.preprocessSegments("おはよう"), ["おはよう\u{3002}"])
        XCTAssertEqual(preprocessor.preprocessSegments("おはよう", mode: .prompt), ["おはよう\u{3002}"])

        // Consecutive punctuation collapse and whitespace/pure-punctuation filtering.
        XCTAssertEqual(preprocessor.preprocessSegments("本当に?!?!"), ["\u{3002}本当に?"])
        XCTAssertEqual(preprocessor.preprocessSegments("本当にそう?!?!"), ["本当にそう?"])
        XCTAssertEqual(preprocessor.preprocessSegments("   \n\n  "), [])
        XCTAssertEqual(preprocessor.preprocessSegments("...!!!"), [])

        // Half-width spaces collapse to one; full-width U+3000 is preserved.
        XCTAssertEqual(
            preprocessor.normalizeJapanese("ここは  半角   と\u{3000}全角"),
            "ここは 半角 と\u{3000}全角"
        )

        let split = preprocessor.splitForOpenJTalk("成功率は99.9％？\u{3000}ちょっと待って！")
        XCTAssertEqual(split.chunks, ["成功率は99", "9パーセント", "", "ちょっと待って", ""])
        XCTAssertEqual(split.marks, [".", "？", "\u{3000}", "！"])
    }

    func testFullContextLabelParserAndV2Parity() throws {
        let stub = StubLabelProvider([
            "今日はとても良い天気ですね": Self.weatherLabels,
            "成功率は99": Self.pctChunk1Labels,
            "9パーセント": Self.pctChunk2Labels,
            "ちょっと待って": Self.pctChunk3Labels,
        ])
        let frontend = JapaneseOpenJTalkFrontend(labelProvider: stub)
        XCTAssertEqual(frontend.frontendID, "ja-openjtalk")
        XCTAssertEqual(frontend.symbolSet, "gsv-symbols-v2")

        let weatherSegments = try frontend.process(text: "今日はとても良い天気ですね。")
        XCTAssertEqual(weatherSegments.count, 1)
        XCTAssertEqual(weatherSegments[0].language, "ja")
        XCTAssertEqual(weatherSegments[0].phoneIDs, Self.weatherExpectedIDs)

        let pctSegments = try frontend.process(text: "成功率は99.9％？\u{3000}ちょっと待って！")
        XCTAssertEqual(pctSegments.count, 1)
        XCTAssertEqual(pctSegments[0].phoneIDs, Self.pctExpectedIDs)

        XCTAssertEqual(try frontend.process(text: "   \n  "), [])
    }

    func testShortUtteranceDotRetry() throws {
        let stub = StubLabelProvider([
            "あ": Self.shortALabels,
        ])
        let frontend = JapaneseOpenJTalkFrontend(labelProvider: stub)
        let segments = try frontend.process(text: "あ")
        XCTAssertEqual(segments.count, 1)
        XCTAssertEqual(segments[0].text, ".\u{3002}あ\u{3002}")
        XCTAssertEqual(segments[0].phoneIDs, [3, 3, 96, 3])
    }

    private static let greetingLabels: [String] = [
        "xx^xx-sil+o=h/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:4_4%0_xx_xx/H:xx_xx/I:xx-xx@xx+xx&xx-xx|xx+xx/J:1_4/K:1+1-4",
        "xx^sil-o+h=a/A:-3+1+4/B:xx-xx_xx/C:09_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:4_4#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-4@1+1&1-1|1+4/J:xx_xx/K:1+1-4",
        "sil^o-h+a=y/A:-2+2+3/B:xx-xx_xx/C:09_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:4_4#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-4@1+1&1-1|1+4/J:xx_xx/K:1+1-4",
        "o^h-a+y=o/A:-2+2+3/B:xx-xx_xx/C:09_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:4_4#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-4@1+1&1-1|1+4/J:xx_xx/K:1+1-4",
        "h^a-y+o=o/A:-1+3+2/B:xx-xx_xx/C:09_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:4_4#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-4@1+1&1-1|1+4/J:xx_xx/K:1+1-4",
        "a^y-o+o=sil/A:-1+3+2/B:xx-xx_xx/C:09_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:4_4#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-4@1+1&1-1|1+4/J:xx_xx/K:1+1-4",
        "y^o-o+sil=xx/A:0+4+1/B:xx-xx_xx/C:09_xx+xx/D:xx+xx_xx/E:xx_xx!xx_xx-xx/F:4_4#0_xx@1_1|1_4/G:xx_xx%xx_xx_xx/H:xx_xx/I:1-4@1+1&1-1|1+4/J:xx_xx/K:1+1-4",
        "o^o-sil+xx=xx/A:xx+xx+xx/B:xx-xx_xx/C:xx_xx+xx/D:xx+xx_xx/E:4_4!0_xx-xx/F:xx_xx#xx_xx@xx_xx|xx_xx/G:xx_xx%xx_xx_xx/H:1_4/I:xx-xx@xx+xx&xx-xx|xx+xx/J:xx_xx/K:1+1-4",
    ]

    func testRecursiveOversizedSubsplit() throws {
        let stub = StubLabelProvider([
            "おはよう": Self.greetingLabels,
        ])
        let frontend = JapaneseOpenJTalkFrontend(labelProvider: stub, maxTargetPhones: 16)
        let segments = try frontend.process(text: "おはよう。おはよう。おはよう。")
        XCTAssertEqual(segments.count, 2)
        XCTAssertEqual(segments[0].phoneIDs.count, 16)
        XCTAssertEqual(segments[1].phoneIDs.count, 8)
    }

    func testOpenJTalkProviderValidationAndMode() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("gsv-frontend-ja-test-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: tempDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }

        let missingDic = tempDir.appendingPathComponent("missing-dic", isDirectory: true)
        XCTAssertThrowsError(try OpenJTalkLabelProvider(dictionaryURL: missingDic)) { error in
            XCTAssertEqual(error as? GSVFrontendJAError, .dictionaryMissing(missingDic.path))
        }

        let missingUserDict = tempDir.appendingPathComponent("missing-user.dict")
        XCTAssertThrowsError(
            try OpenJTalkLabelProvider(dictionaryURL: tempDir, userDictionaryURL: missingUserDict)
        ) { error in
            XCTAssertEqual(error as? GSVFrontendJAError, .userDictionaryMissing(missingUserDict.path))
        }

        #if GSV_HAS_OPENJTALK
        XCTAssertTrue(OpenJTalkLabelProvider.isNativeBackendAvailable)
        XCTAssertThrowsError(try OpenJTalkLabelProvider(dictionaryURL: tempDir)) { error in
            guard case .extractionFailed = (error as? GSVFrontendJAError) else {
                return XCTFail("Expected extractionFailed for empty dictionary directory, got \(error)")
            }
        }
        #else
        XCTAssertFalse(OpenJTalkLabelProvider.isNativeBackendAvailable)
        XCTAssertThrowsError(try OpenJTalkLabelProvider(dictionaryURL: tempDir)) { error in
            XCTAssertEqual(error as? GSVFrontendJAError, .openJTalkNotBuilt)
        }
        #endif
    }

    #if GSV_HAS_OPENJTALK
    func testLiveOpenJTalkParityWithPythonGolden() throws {
        guard let dicPath = ProcessInfo.processInfo.environment["GSV_OPENJTALK_DIC"], !dicPath.isEmpty else {
            throw XCTSkip("Set GSV_OPENJTALK_DIC to run live OpenJTalk parity test")
        }
        let dicURL = URL(fileURLWithPath: dicPath, isDirectory: true)
        let frontend = try JapaneseOpenJTalkFrontend(dictionaryURL: dicURL)

        let weather = try frontend.process(text: "今日はとても良い天気ですね。")
        XCTAssertEqual(weather.count, 1)
        XCTAssertEqual(weather[0].phoneIDs, Self.weatherExpectedIDs)

        let pct = try frontend.process(text: "成功率は99.9％？\u{3000}ちょっと待って！")
        XCTAssertEqual(pct.count, 1)
        XCTAssertEqual(pct[0].phoneIDs, Self.pctExpectedIDs)

        let greeting = try frontend.process(text: "おはよう。")
        XCTAssertEqual(greeting.count, 1)
        XCTAssertEqual(greeting[0].phoneIDs, [229, 322, 158, 96, 318, 229, 229, 3])

        let shortA = try frontend.process(text: "あ")
        XCTAssertEqual(shortA.count, 1)
        XCTAssertEqual(shortA[0].phoneIDs, [3, 3, 96, 3])

        let asciiExpected: [Int32] = [
            129, 322, 129, 96, 323, 160, 252, 229, 86, 221, 160, 322, 160, 86, 245, 160, 323, 160,
            86, 252, 160, 323, 160, 229, 86, 253, 254, 322, 222, 96, 126, 252, 129, 86, 250, 96,
            322, 64, 225, 96, 323, 64, 86, 227, 160, 322, 250, 129, 64, 158, 129, 323, 248, 254,
            253, 254, 227, 229, 86, 222, 229, 322, 96, 129, 323, 225, 254, 86, 129, 322, 248, 254,
            250, 254, 323, 160, 248, 229, 64, 229, 86, 96, 322, 160, 323, 229, 229, 129, 250, 254,
            252, 229, 86, 316, 96, 322, 160, 155, 96, 160, 222, 129, 323, 129, 318, 254, 227, 229,
            86, 129, 322, 129, 245, 160, 160, 323, 96, 160, 127, 129, 86, 221, 129, 322, 160, 250,
            229, 64, 251, 254, 323, 252, 229, 222, 254, 86, 250, 254, 322, 248, 254, 3,
        ]
        let ascii = try frontend.process(
            text: "AIとGPTを使って32000HzのCoreML推論をiOSとWi-Fi経由のAPIでJSON取得する。"
        )
        XCTAssertEqual(ascii.count, 1)
        XCTAssertEqual(ascii[0].phoneIDs, asciiExpected)
    }
    #endif
}
