plugins {
    alias(libs.plugins.android.application)
}

android {
    namespace = "com.hyind.imageproclib"
    compileSdk {
        version = release(37)
    }

    defaultConfig {
        applicationId = "com.hyind.imageproclib"
        minSdk = 26
        targetSdk = 37
        versionCode = 1
        versionName = "1.0"

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"

        externalNativeBuild {
            cmake {
                // OpenCV Android SDK 的静态库按 c++_shared 构建，这里必须保持一致；
                // 用 c++_shared 时 AGP 会自动把 NDK 的 libc++_shared.so 打进 APK。
                arguments += "-DANDROID_STL=c++_shared"
            }
        }
    }

    buildTypes {
        debug {
            // 调试包保留模拟器（x86_64）和真机（arm64-v8a）两套 ABI，方便在模拟器上开发
            ndk {
                abiFilters += listOf("arm64-v8a", "x86_64")
            }
        }
        release {
            // 发布包只给真机：只打 arm64-v8a，去掉 x86_64 的 OpenCV 静态库和 ORT
            ndk {
                abiFilters += "arm64-v8a"
            }
            optimization {
                enable = true
                packageScope = setOf("androidx.**", "kotlin.**", "kotlinx.**")
            }
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_11
        targetCompatibility = JavaVersion.VERSION_11
    }
    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }
    buildFeatures {
        viewBinding = true
    }
}

dependencies {
    implementation(libs.appcompat)
    implementation(libs.constraintlayout)
    implementation(libs.material)
    implementation(libs.camera.core)
    implementation(libs.camera.camera2)
    implementation(libs.camera.lifecycle)
    implementation(libs.camera.view)
    testImplementation(libs.junit)
    androidTestImplementation(libs.espresso.core)
    androidTestImplementation(libs.ext.junit)

}