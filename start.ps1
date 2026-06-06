$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    throw "Virtual environment not found. Run setup.ps1 first."
}

Write-Host "Starting Private PDF RAG at http://localhost:8000"
& ".venv\Scripts\python.exe" -m rag_chatbot.cli serve --host 127.0.0.1 --port 8000

