#!/bin/bash
# Crée ~/Applications/Photo3D.app qui lance Photo3D depuis le dossier d'installation.
set -e
APP_DIR="${1:-$(cd "$(dirname "$0")/.." && pwd)}"
DEST="$HOME/Applications/Photo3D.app"
chmod +x "$APP_DIR"/*.command "$APP_DIR"/*.sh "$APP_DIR"/tools/*.sh "$APP_DIR"/tools/*.command 2>/dev/null || true
mkdir -p "$DEST/Contents/MacOS" "$DEST/Contents/Resources" "$HOME/Library/Logs"
cat > "$DEST/Contents/MacOS/Photo3D" <<SH
#!/bin/bash
exec /bin/bash "$APP_DIR/tools/launch.sh" >> "\$HOME/Library/Logs/Photo3D.log" 2>&1
SH
chmod +x "$DEST/Contents/MacOS/Photo3D"
cp "$APP_DIR/tools/Photo3D.icns" "$DEST/Contents/Resources/Photo3D.icns"
VERSION="$(cat "$APP_DIR/VERSION" 2>/dev/null || echo 0.1.0)"
cat > "$DEST/Contents/Info.plist" <<PL
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Photo3D</string>
  <key>CFBundleDisplayName</key><string>Photo3D</string>
  <key>CFBundleIdentifier</key><string>com.technoseb27.photo3d</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleShortVersionString</key><string>$VERSION</string>
  <key>CFBundleExecutable</key><string>Photo3D</string>
  <key>CFBundleIconFile</key><string>Photo3D</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
</dict></plist>
PL
touch "$DEST"
echo "Application créée : $DEST"
