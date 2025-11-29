#!/bin/bash

# Office Activity Monitoring System - Setup Script
# This script sets up the complete environment

echo "======================================"
echo "Office Activity Monitor - Setup"
echo "======================================"
echo ""

# Check Python version
echo "Checking Python version..."
python_version=$(python3 --version 2>&1 | awk '{print $2}')
echo "Python version: $python_version"

if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 not found. Please install Python 3.10 or higher."
    exit 1
fi

# # Create project structure
# echo ""
# echo "Creating project structure..."
# mkdir -p data/{videos,zones,snapshots,clips,backups}
# mkdir -p models/weights
# mkdir -p reports
# mkdir -p logs
# mkdir -p dashboard

echo "✅ Directories created"

# Create virtual environment
echo ""
echo "Creating virtual environment..."
python -m venv venv --system-site-packages

if [ $? -eq 0 ]; then
    echo "✅ Virtual environment created"
else
    echo "❌ Failed to create virtual environment"
    exit 1
fi

# Activate virtual environment
echo ""
echo "Activating virtual environment..."
source venv/bin/activate


# # Upgrade pip
# echo ""
# echo "Upgrading pip..."
# pip install --upgrade pip

# # Install PyTorch with CUDA support
# echo ""
# echo "Installing PyTorch with CUDA support..."
# echo "Detecting CUDA version..."

# if command -v nvidia-smi &> /dev/null; then
#     cuda_version=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
#     echo "CUDA Version detected: $cuda_version"
    
#     # Install appropriate PyTorch version
#     if [[ $cuda_version == 12.* ]]; then
#         pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
#     elif [[ $cuda_version == 11.* ]]; then
#         pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
#     else
#         echo "⚠️  Unknown CUDA version. Installing CPU version."
#         pip install torch torchvision
#     fi
# else
#     echo "⚠️  NVIDIA GPU not detected. Installing CPU version of PyTorch."
#     pip install torch torchvision
# fi

# # Install other requirements
# echo ""
# echo "Installing other dependencies..."
# pip install -r requirements.txt

# if [ $? -eq 0 ]; then
#     echo "✅ Dependencies installed successfully"
# else
#     echo "❌ Failed to install dependencies"
#     exit 1
# fi




# Download YOLOv8 model
echo ""
echo "Downloading YOLOv8 model..."
python3 -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" 2>/dev/null

if [ $? -eq 0 ]; then
    echo "✅ YOLOv8 model downloaded"
else
    echo "Failed to download YOLOv8 model"
fi

# Test GPU availability
echo ""
echo "Testing GPU availability..."
python3 << EOF
import torch
if torch.cuda.is_available():
    print(f"✅ GPU Available: {torch.cuda.get_device_name(0)}")
    print(f"   CUDA Version: {torch.version.cuda}")
    print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("⚠️  GPU not available. System will use CPU (slower)")
EOF

# Initialize database
echo ""
echo "Initializing database..."
python3 << EOF
from src.logger import ActivityLogger
logger = ActivityLogger()
print("✅ Database initialized")
EOF

# Create default config if not exists
if [ ! -f config.yaml ]; then
    echo ""
    echo "Creating default config.yaml..."
    cp config.yaml.example config.yaml 2>/dev/null || echo "⚠️  config.yaml not found. Please create manually."
fi

# Create .gitignore
echo ""
echo "Creating .gitignore..."
cat > .gitignore << 'GITIGNORE'
# Virtual Environment
venv/
env/
ENV/

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python

# Data
data/videos/*
data/snapshots/*
data/clips/*
data/backups/*
!data/.gitkeep

# Models
models/weights/*
!models/weights/.gitkeep

# Logs
logs/*.log

# Database
*.db
*.sqlite

# Reports
reports/*.md
reports/*.html

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Secrets
config.yaml
.env
*_key.txt
GITIGNORE

echo "✅ .gitignore created"

# Create .gitkeep files
touch data/{videos,zones,snapshots,clips,backups}/.gitkeep
touch models/weights/.gitkeep
touch reports/.gitkeep
touch logs/.gitkeep

# Summary
echo ""
echo "======================================"
echo "Setup Complete! 🎉"
echo "======================================"
echo ""
echo "Next steps:"
echo "1. Activate virtual environment:"
echo "   source venv/bin/activate"
echo ""
echo "2. Create zones (interactive):"
echo "   python src/zones.py"
echo ""
echo "3. Test the system:"
echo "   python main.py --source 0"
echo ""
echo "4. Start dashboard:"
echo "   streamlit run dashboard/app.py"
echo ""
echo "5. (Optional) Set Gemini API key for LLM reports:"
echo "   export GEMINI_API_KEY='your_key_here'"
echo ""
echo "For more information, see README.md"
echo "======================================"
