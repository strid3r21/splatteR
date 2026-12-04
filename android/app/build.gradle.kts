import java.util.Properties

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

// Release signing: keystore.properties next to this project (local builds) or
// SPLATTER_KEYSTORE_* environment variables (CI). Without either, a debug-signed build.
val keyProps = Properties().apply {
    val f = rootProject.file("keystore.properties")
    if (f.exists()) f.inputStream().use { load(it) }
}
fun signingValue(prop: String, env: String): String? = keyProps.getProperty(prop) ?: System.getenv(env)
val storePath = signingValue("storeFile", "SPLATTER_KEYSTORE_FILE")

android {
    namespace = "com.splatter.app"
    compileSdk = 35
    ndkVersion = "27.1.12297006"

    defaultConfig {
        applicationId = "com.splatter.app"
        minSdk = 29
        targetSdk = 35
        versionCode = (System.getenv("SPLATTER_VERSION_CODE") ?: "1").toInt()
        versionName = System.getenv("SPLATTER_VERSION_NAME") ?: "1.0"
        // native splat viewer: 64-bit ARM covers current phones and every Quest
        ndk { abiFilters += listOf("arm64-v8a") }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    // Two apps from one project, installable side by side:
    //  classic   = splatteR (com.splatter.app): the original web-view app
    //  splatter2 = Splatter2 (com.splatter.app2): adds the native GPU-sorted splat viewer
    flavorDimensions += "app"
    productFlavors {
        create("classic") {
            dimension = "app"
            applicationId = "com.splatter.app"
            resValue("string", "app_name", "splatteR")
            buildConfigField("boolean", "NATIVE_VIEWER", "false")
        }
        create("splatter2") {
            dimension = "app"
            applicationId = "com.splatter.app2"
            resValue("string", "app_name", "Splatter2")
            buildConfigField("boolean", "NATIVE_VIEWER", "true")
        }
    }
    buildFeatures {
        buildConfig = true
        prefab = true // OpenXR loader headers + library for the Quest viewer
    }

    signingConfigs {
        if (storePath != null) {
            create("release") {
                storeFile = file(storePath)
                storePassword = signingValue("storePassword", "SPLATTER_KEYSTORE_PASSWORD")
                keyAlias = signingValue("keyAlias", "SPLATTER_KEY_ALIAS")
                keyPassword = signingValue("keyPassword", "SPLATTER_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            signingConfig = if (storePath != null) signingConfigs.getByName("release") else signingConfigs.getByName("debug")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    // Khronos OpenXR loader (Quest immersive viewer); prefab exposes it to CMake
    implementation("org.khronos.openxr:openxr_loader_for_android:1.1.65")
}
