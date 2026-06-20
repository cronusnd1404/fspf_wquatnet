#!/bin/bash
# Auto setup Git for this workspace with specific user credentials

echo "Initializing Git repository..."
git init

echo "Configuring local user name and email..."
git config user.name "cronusnd1404"
git config user.email "ngocdat1312004@gmail.com"

echo "Setting remote origin..."
git remote add origin https://github.com/cronusnd1404/fspf_wquatnet.git
git branch -m main

echo "Creating .gitignore file..."
cat << 'EOF' > .gitignore
# Virtual environment
.venv/
venv/
ENV/

# Python cache
__pycache__/
*.pyc
*.pyo
*.pyd
.pytest_cache/
.ipynb_checkpoints/

# User exclusions
backup/
AdaFace/
AdaDistill/

# IDE settings
.vscode/
.idea/
*.suo
*.ntvs*
*.njsproj
*.sln
*.swp

# Agent workspace
.agents/

# Logs and databases
*.log
*.sqlite3
fspf_ada/data/database/
fspf_ada/data/reference_faces/
fspf_ada/output_record.mp4

# Large weights and model files
fspf_ada/weights/
feature-space-pose-frontalization/models/
fspf_ada/record_files/
EOF

echo "Git setup completed successfully for this workspace!"
echo "Username: cronusnd1404"
echo "Email: ngocdat1312004@gmail.com"
echo "Remote: https://github.com/cronusnd1404/fspf_wquatnet.git"
