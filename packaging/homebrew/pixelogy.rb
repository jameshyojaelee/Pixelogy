cask "pixelogy" do
  version "0.3.0"
  sha256 "0000000000000000000000000000000000000000000000000000000000000000"

  url "https://github.com/jameshyojaelee/Pixelogy/releases/download/v#{version}/Pixelogy_#{version}_universal.dmg"
  name "Pixelogy"
  desc "Local-first pure-Rust bio-imaging and quantitative analysis workbench"
  homepage "https://github.com/jameshyojaelee/Pixelogy"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on macos: ">= :big_sur"

  app "Pixelogy.app"

  zap trash: [
    "~/.pixelogy",
    "~/Library/Application Support/org.pixelogy.desktop",
    "~/Library/Caches/org.pixelogy.desktop",
    "~/Library/Preferences/org.pixelogy.desktop.plist",
    "~/Library/Saved Application State/org.pixelogy.desktop.savedState",
    "~/Library/WebKit/org.pixelogy.desktop",
  ]

  caveats <<~EOS
    Pixelogy ships with zero bundled ML weights (< 35 MiB desktop app).
    Optional ONNX models are downloaded only on explicit user opt-in with
    SHA-256 verification and are blocked in Air-Gapped mode.
  EOS
end
