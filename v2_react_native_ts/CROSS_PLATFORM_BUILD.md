# Cross-Platform Build & Antivirus/Signing Guide (Version 2.0)

## 1. Windows Setup Installer (`BrainTumorDetector_v2.0_Setup.exe`)
Built via Electron + `electron-builder` (NSIS installer, no PyInstaller `--onefile` bootloader, no UPX compression):
```powershell
cd C:\Download\brain_tumor\v2_react_native_ts
npm run build:win
```
Output: `C:\Download\brain_tumor\releases\v2_dist\BrainTumorDetector_v2.0_Setup.exe`

### Why Version 2 avoids PyInstaller Antivirus False Positives
- Version 1 used PyInstaller `--onefile`, whose self-extracting bootloader (`%TEMP%\_MEI...`) is frequently flagged by heuristic antivirus engines.
- Version 2 uses a standard **TypeScript + React Native Web + Electron + NSIS Setup** architecture with clean metadata (`asInvoker`, no UPX packing, standard Chromium/Node binaries).
- For **production distribution** with zero Windows Defender SmartScreen warnings on unknown PCs, sign the installer with an **OV or EV Code Signing Certificate** using `scripts/sign-windows-setup.ps1`.

## 2. macOS (`.dmg`)
Run on a macOS machine (or GitHub Actions `macos-latest`):
```bash
cd v2_react_native_ts
npm install
npm run build:mac
```

## 3. Android (`.apk` / `.aab`)
Uses the shared React Native + TypeScript codebase with `mobile/app.json` and `onnxruntime-react-native`:
```bash
npx expo prebuild --platform android
npx expo run:android --variant release
# Or cloud build via EAS:
npx eas build --platform android --profile production
```

## 4. iOS (using `xtool` — works on Linux, WSL, or macOS without Xcode!)
1. Build the React Native TypeScript web bundle:
   ```bash
   cd v2_react_native_ts
   npm run build:web
   mkdir -p ios-xtool/Sources/Resources
   cp -r dist ios-xtool/Sources/Resources/dist
   ```
2. Install `xtool` (https://xtool.sh) on WSL/Linux/macOS and authenticate with your Apple ID:
   ```bash
   xtool setup
   cd ios-xtool
   xtool dev          # Builds & installs directly onto connected iPhone/iPad
   ```
