#!/usr/bin/env bash

set -euo pipefail

REPO_URL="${1:-}"
COMMIT_MSG="${2:-Update code}"

# Check Git installation
if ! command -v git &> /dev/null; then
    echo "Error: Git is not installed."
    exit 1
fi

# Initialize Git repository if needed
if ! git rev-parse --is-inside-work-tree &> /dev/null; then
    git init -b main
fi

# Configure remote repository
if git remote get-url origin &> /dev/null; then
    if [[ -n "$REPO_URL" && "$REPO_URL" != "$(git remote get-url origin)" ]]; then
        echo "Error: origin already points to another repository."
        git remote -v
        exit 1
    fi
else
    if [[ -z "$REPO_URL" ]]; then
        echo "Error: Please provide a GitHub repository URL."
        exit 1
    fi

    git remote add origin "$REPO_URL"
fi

# Get current branch
BRANCH=$(git symbolic-ref --short HEAD)

# Stage all changes
git add -A

# Commit changes
if ! git diff --cached --quiet; then
    git commit -m "$COMMIT_MSG"
else
    echo "No changes to commit."
fi

# Push to GitHub
git push -u origin "$BRANCH"

echo "================================"
echo "Successfully pushed to GitHub!"
echo "Repository: $(git remote get-url origin)"
echo "Branch: $BRANCH"
echo "================================"
