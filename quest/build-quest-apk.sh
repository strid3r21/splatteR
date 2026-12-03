#!/usr/bin/env bash
# Build splatteR for Meta Quest: a Trusted Web Activity packaged with Meta's Bubblewrap.
# It runs your splatteR site inside the Quest Browser engine (unlike the phone app's
# WebView), so WebXR VR works. It opens as a 2D window; press VR in the app to go immersive.
#
#   quest/build-quest-apk.sh https://splatter.example.com
#
# Output: ~/Desktop/splatteR-quest.apk (sideload: adb install -r ~/Desktop/splatteR-quest.apk)
# It also writes frontend/public/.well-known/assetlinks.json: commit + deploy it so the
# site vouches for the app (without it the app shows a browser URL bar).
#
# Signing key: the phone app's (android/keystore.properties), or set
# QUEST_KEYSTORE / QUEST_KEY_ALIAS / QUEST_KEYSTORE_PASSWORD / QUEST_KEY_PASSWORD.
set -euo pipefail

URL="${1:-}"
if [[ ! "$URL" =~ ^https://[^/]+ ]]; then
  echo "usage: $0 https://your-splatter-host   (HTTPS is required for WebXR)" >&2
  exit 1
fi
ORIGIN="${BASH_REMATCH[0]}"
HOST="${ORIGIN#https://}"
ICON_BASE="${QUEST_ASSET_BASE:-$ORIGIN}"   # where the build downloads the manifest + icons from

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/quest/build"
BW_VERSION="1.24.1"
PACKAGE="${QUEST_PACKAGE:-com.splatter.quest}"
mkdir -p "$BUILD"

# ---- signing key ----
if [[ -z "${QUEST_KEYSTORE:-}" && -f "$ROOT/android/keystore.properties" ]]; then
  prop() { sed -n "s/^$1=//p" "$ROOT/android/keystore.properties" | tail -1; }
  QUEST_KEYSTORE="$(prop storeFile)"
  QUEST_KEY_ALIAS="$(prop keyAlias)"
  QUEST_KEYSTORE_PASSWORD="$(prop storePassword)"
  QUEST_KEY_PASSWORD="$(prop keyPassword)"
fi
: "${QUEST_KEYSTORE:?no signing key: create android/keystore.properties or set QUEST_KEYSTORE}"
: "${QUEST_KEY_ALIAS:?set QUEST_KEY_ALIAS}" "${QUEST_KEYSTORE_PASSWORD:?}" "${QUEST_KEY_PASSWORD:?}"

# ---- JDK 17 + Android SDK for Bubblewrap ----
BWCONF="$HOME/.bubblewrap/config.json"
if [[ ! -f "$BWCONF" ]]; then
  JDK_DIR="$HOME/.bubblewrap/jdk17"
  if [[ ! -f "$JDK_DIR/release" ]]; then
    echo "Downloading JDK 17 (Bubblewrap needs exactly 17) into $JDK_DIR ..."
    mkdir -p "$JDK_DIR"
    curl -fsSL "https://api.adoptium.net/v3/binary/latest/17/ga/linux/x64/jdk/hotspot/normal/eclipse" \
      | tar -xz -C "$JDK_DIR" --strip-components=1
  fi
  SDK="${ANDROID_HOME:-$(sed -n 's/^sdk.dir=//p' "$ROOT/android/local.properties" 2>/dev/null || true)}"
  SDK="${SDK:-$HOME/Android/Sdk}"
  [[ -d "$SDK/cmdline-tools/latest/bin" ]] || { echo "Android SDK with cmdline-tools not found (set ANDROID_HOME)" >&2; exit 1; }
  # Bubblewrap wants sdkmanager in <sdk>/bin: a shim of links into the normal SDK
  SHIM="$HOME/.bubblewrap/android_sdk"
  mkdir -p "$SHIM"
  ln -sfn "$SDK/cmdline-tools/latest/bin" "$SHIM/bin"
  for d in build-tools platforms platform-tools licenses cmdline-tools; do
    mkdir -p "$SDK/$d"
    ln -sfn "$SDK/$d" "$SHIM/$d"
  done
  printf '{"jdkPath":"%s","androidSdkPath":"%s"}\n' "$JDK_DIR" "$SHIM" > "$BWCONF"
fi

# ---- app description ----
VERSION_CODE="$(git -C "$ROOT" rev-list --count HEAD 2>/dev/null || echo 1)"
VERSION_NAME="1.0.$VERSION_CODE"
QUEST_KEYSTORE="$QUEST_KEYSTORE" QUEST_KEY_ALIAS="$QUEST_KEY_ALIAS" \
ORIGIN="$ORIGIN" HOST="$HOST" ICON_BASE="$ICON_BASE" PACKAGE="$PACKAGE" \
VERSION_CODE="$VERSION_CODE" VERSION_NAME="$VERSION_NAME" OUT="$BUILD/twa-manifest.json" node <<'EOF'
const e = process.env;
const m = {
  packageId: e.PACKAGE,
  host: e.HOST,
  name: "splatteR",
  launcherName: "splatteR",
  display: "standalone",
  orientation: "landscape",
  themeColor: "#0B0E14",
  themeColorDark: "#0B0E14",
  navigationColor: "#0B0E14",
  navigationColorDark: "#0B0E14",
  navigationDividerColor: "#0B0E14",
  navigationDividerColorDark: "#0B0E14",
  backgroundColor: "#0B0E14",
  enableNotifications: false,
  startUrl: "/",
  iconUrl: `${e.ICON_BASE}/icons/icon-512.png`,
  maskableIconUrl: `${e.ICON_BASE}/icons/maskable-512.png`,
  splashScreenFadeOutDuration: 300,
  signingKey: { path: e.QUEST_KEYSTORE, alias: e.QUEST_KEY_ALIAS },
  appVersionName: e.VERSION_NAME,
  appVersion: e.VERSION_NAME,
  appVersionCode: Number(e.VERSION_CODE),
  shortcuts: [],
  generatorApp: "bubblewrap-cli",
  webManifestUrl: `${e.ICON_BASE}/manifest.json`,
  fallbackType: "customtabs",
  features: {},
  alphaDependencies: { enabled: false },
  enableSiteSettingsShortcut: false,
  isChromeOSOnly: false,
  isMetaQuest: true,
  // windowed app with the normal UI; VR starts from the VR buttons
  horizonOSAppMode: "2D",
  fullScopeUrl: `${e.ORIGIN}/`,
  minSdkVersion: 23,
  fingerprints: [],
  additionalTrustedOrigins: [],
  retainedBundles: [],
};
require("fs").writeFileSync(e.OUT, JSON.stringify(m, null, 2));
EOF

BW=(npx -y "@meta-quest/bubblewrap-cli@$BW_VERSION")
cd "$BUILD"
echo "Generating the Android project ..."
"${BW[@]}" update --skipVersionUpgrade

# Meta's guide: target SDK 34, and jcenter is gone
GRADLE="$BUILD/app/build.gradle"
if [[ -f "$GRADLE" ]]; then
  sed -i -E 's/^(\s*)targetSdkVersion\s+[0-9]+/\1\/\/noinspection ExpiredTargetSdkVersion\n\1targetSdkVersion 34/' "$GRADLE"
fi
sed -i 's/jcenter()/mavenCentral()/g' "$BUILD"/build.gradle "$GRADLE" 2>/dev/null || true

echo "Building ..."
BUBBLEWRAP_KEYSTORE_PASSWORD="$QUEST_KEYSTORE_PASSWORD" BUBBLEWRAP_KEY_PASSWORD="$QUEST_KEY_PASSWORD" \
  "${BW[@]}" build --skipPwaValidation

cp "$BUILD/app-release-signed.apk" "$HOME/Desktop/splatteR-quest.apk"

# ---- Digital Asset Links: the site vouches for this app ----
FP="$(keytool -list -v -keystore "$QUEST_KEYSTORE" -alias "$QUEST_KEY_ALIAS" -storepass "$QUEST_KEYSTORE_PASSWORD" \
  | sed -n 's/^\s*SHA256: //p' | head -1)"
mkdir -p "$ROOT/frontend/public/.well-known"
cat > "$ROOT/frontend/public/.well-known/assetlinks.json" <<EOF
[
  {
    "relation": ["delegate_permission/common.handle_all_urls"],
    "target": {
      "namespace": "android_app",
      "package_name": "$PACKAGE",
      "sha256_cert_fingerprints": ["$FP"]
    }
  }
]
EOF

echo
echo "Built ~/Desktop/splatteR-quest.apk (version $VERSION_NAME)"
echo "Install:  adb install -r ~/Desktop/splatteR-quest.apk"
echo "Then deploy frontend/public/.well-known/assetlinks.json (commit + push, update the container)"
echo "and check $ORIGIN/.well-known/assetlinks.json loads, or the app shows a URL bar."
