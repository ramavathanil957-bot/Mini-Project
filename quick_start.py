#!/usr/bin/env python3
"""
Quick start script for immediate testing without dataset download
"""

import os
import sys
import subprocess

def install_dependencies():
    """Install required dependencies"""
    print("Installing dependencies...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def run_lightweight_training():
    """Run the lightweight training"""
    print("\nStarting lightweight training...")
    try:
        subprocess.check_call([sys.executable, "train_lightweight.py"])
        print("✅ Lightweight training completed!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed: {e}")
        return False

def launch_web_app():
    """Launch the web application"""
    print("\nLaunching web application...")
    print("Web app will be available at: http://localhost:7860")
    try:
        subprocess.call([sys.executable, "app.py"])
    except KeyboardInterrupt:
        print("\nWeb app stopped by user")
    except Exception as e:
        print(f"❌ Failed to launch web app: {e}")

def main():
    """Main quick start function"""
    print("=" * 60)
    print("🚀 SKIN CANCER DETECTION - QUICK START")
    print("=" * 60)
    print("\nThis script will:")
    print("1. Install all required dependencies")
    print("2. Create a minimal synthetic dataset")
    print("3. Train a lightweight model")
    print("4. Launch the web interface")
    print("\n⚠️  This uses synthetic data for testing only.")
    print("   For real medical use, download HAM10000 dataset.")
    print("=" * 60)
    
    # Step 1: Install dependencies
    if not install_dependencies():
        print("❌ Cannot proceed without dependencies")
        return
    
    # Step 2: Train lightweight model
    if not run_lightweight_training():
        print("❌ Cannot proceed without trained model")
        return
    
    # Step 3: Launch web app
    print("\n🎉 Setup complete! Launching web interface...")
    launch_web_app()

if __name__ == "__main__":
    main()
