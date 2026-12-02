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

    defaultConfig {
        applicationId = "com.splatter.app"
        minSdk = 29
        targetSdk = 35
        versionCode = (System.getenv("SPLATTER_VERSION_CODE") ?: "1").toInt()
        versionName = System.getenv("SPLATTER_VERSION_NAME") ?: "1.0"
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
