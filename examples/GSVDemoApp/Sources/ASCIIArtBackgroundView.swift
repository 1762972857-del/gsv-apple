import SwiftUI

struct ASCIIArtBackgroundView: View {
    let isActive: Bool

    private static let obsidian = Color(red: 19.0 / 255.0, green: 21.0 / 255.0, blue: 24.0 / 255.0)

    private static let gsvGlyphs = [
        #" .d8888b.   .d8888b.  Yb     dP"#,
        #"d88P  Y88b d88P  "88b Y8b   d8P"#,
        #"888    888 `Y88b.     `88b d88'"#,
        #"888    888   "Y888b.   Y88b88P "#,
        #"Y88b  d888 d88.  d88P   Y888P  "#,
        #" "Y8888888  "Y8888P"     Y8P   "#,
        #"       888                     "#,
        #"Y8b.  d88P                     "#,
        #" "Y8888P"                      "#,
    ].joined(separator: "\n")

    private static let appleGlyphs = [
        #"                                888            "#,
        #"                                888            "#,
        #" .d8888b.   88888b.   88888b.   888   .d8888b. "#,
        #"     "Y88b  888 "88b  888 "88b  888  d88P  Y88b"#,
        #" .d8888888  888  888  888  888  888  8888888888"#,
        #"888    888  888  888  888  888  888  888       "#,
        #"Y88b.  888  888 d88P  888 d88P  888  Y88b.  d8P"#,
        #" "Y8888888  88888P"   88888P"   888   "Y8888P" "#,
        #"            888       888                      "#,
        #"            888       888                      "#,
    ].joined(separator: "\n")

    private static let logoGradient = LinearGradient(
        colors: [
            Color(red: 0.22, green: 0.91, blue: 1.00),
            Color(red: 0.23, green: 0.51, blue: 0.98),
            Color(red: 0.55, green: 0.36, blue: 0.96),
        ],
        startPoint: .topLeading,
        endPoint: .bottomTrailing
    )

    var body: some View {
        GeometryReader { proxy in
            let width = max(240, proxy.size.width)
            let gsvFontSize = min(15.5, (width * 0.78) / (31.0 * 0.62))
            let appleFontSize = min(12.5, (width * 0.88) / (47.0 * 0.62))

            ZStack {
                Self.obsidian

                RadialGradient(
                    colors: [
                        Color.cyan.opacity(isActive ? 0.16 : 0.09),
                        Color.indigo.opacity(isActive ? 0.11 : 0.05),
                        .clear,
                    ],
                    center: .center,
                    startRadius: 16,
                    endRadius: min(width * 0.72, 320)
                )
                .animation(.easeInOut(duration: 0.45), value: isActive)

                VStack(spacing: 14) {
                    asciiBlock(Self.gsvGlyphs, fontSize: gsvFontSize)
                    asciiBlock(Self.appleGlyphs, fontSize: appleFontSize)
                }
                .padding(.horizontal, 16)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .ignoresSafeArea()
        .accessibilityHidden(true)
    }

    private func asciiBlock(_ text: String, fontSize: CGFloat) -> some View {
        Text(text)
            .font(.system(size: fontSize, weight: .medium, design: .monospaced))
            .lineSpacing(1)
            .multilineTextAlignment(.leading)
            .fixedSize(horizontal: true, vertical: true)
            .foregroundStyle(Self.logoGradient)
            .shadow(color: .cyan.opacity(isActive ? 0.45 : 0.28), radius: isActive ? 20 : 14)
            .shadow(color: .indigo.opacity(isActive ? 0.36 : 0.22), radius: isActive ? 38 : 28)
    }
}
