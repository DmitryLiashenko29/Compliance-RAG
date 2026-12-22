<#
.SYNOPSIS
  Launch Compliance ToS RAG Web UI with a public Cloudflare Quick Tunnel URL for team / defense demos.

.EXAMPLE
  # Using local Ollama on this PC:
  .\share_public.ps1

.EXAMPLE
  # Using a Google Colab Ollama tunnel URL:
  .\share_public.ps1 -OllamaUrl "https://xxxx.trycloudflare.com"
#>
param(
    [string]$OllamaUrl = $env:OLLAMA_BASE_URL,
    [string]$LlmModel = "qwen3:4b",
    [string]$EmbedModel = "qwen3-embedding:0.6b",
    [int]$Port = 8000
)

$env:LOCAL_LLM_BACKEND = "ollama"
if ($OllamaUrl) {
    $env:OLLAMA_BASE_URL = $OllamaUrl
} elseif (-not $env:OLLAMA_BASE_URL) {
    $env:OLLAMA_BASE_URL = "http://127.0.0.1:11434"
}
$env:LOCAL_LLM_MODEL = $LlmModel
$env:LOCAL_EMBED_MODEL = $EmbedModel

Write-Host "LLM Backend: $env:LOCAL_LLM_BACKEND ($env:LOCAL_LLM_MODEL) @ $env:OLLAMA_BASE_URL" -ForegroundColor Cyan
Write-Host "Starting Web UI + Public Cloudflare Tunnel (Press Ctrl+C to stop)..." -ForegroundColor Green

& "$PSScriptRoot\.venv\Scripts\python.exe" "$PSScriptRoot\app.py" --host 127.0.0.1 --port $Port --share
