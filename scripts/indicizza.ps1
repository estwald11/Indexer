# Indice offline di una cartella: sceglie la cartella, prepara Python al primo avvio, crea o aggiorna il file indice.
# Avviato da indicizza.bat (doppio clic, oppure trascinando una cartella sull'icona del .bat).
#
#   indicizza.bat                         -> finestra per scegliere la cartella
#   indicizza.bat "D:\Dati\Progetti"      -> quella cartella
#   indicizza.bat "D:\Dati" -Vettori      -> con la ricerca semantica, senza chiedere
#   indicizza.bat "D:\Dati" -Silenzioso   -> nessuna domanda (per le attivita' pianificate)
#   indicizza.bat "D:\Dati" -AI           -> anche letture dei rimandi e schede dei documenti con Claude
#                                            (-Rimandi / -Sintesi per una sola delle due, -SenzaAI per non chiedere)

param(
    [Parameter(Position = 0)][string]$Cartella = "",
    [switch]$Vettori,
    [switch]$SenzaVettori,
    [switch]$Silenzioso,
    [switch]$AI,
    [switch]$Rimandi,
    [switch]$Sintesi,
    [switch]$SenzaAI,
    [string]$CartellaIndici = ""
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

$Root = Split-Path -Parent $PSScriptRoot
$Venv = Join-Path $Root ".venv"
$Py = Join-Path $Venv "Scripts\python.exe"
if (-not $CartellaIndici) { $CartellaIndici = Join-Path $Root "indici" }

function Write-Titolo($t) { Write-Host ""; Write-Host "== $t" -ForegroundColor Cyan }
function Stop-Errore($t) {
    Write-Host ""; Write-Host "ERRORE: $t" -ForegroundColor Red
    if (-not $Silenzioso) { Read-Host "Premi Invio per chiudere" | Out-Null }
    exit 1
}
function Read-SiNo($domanda, $default) {
    if ($Silenzioso) { return $default }
    $suff = if ($default) { "[S/n]" } else { "[s/N]" }
    $r = Read-Host "$domanda $suff"
    if ([string]::IsNullOrWhiteSpace($r)) { return $default }
    return $r.Trim().ToLower().StartsWith("s") -or $r.Trim().ToLower().StartsWith("y")
}

# --- 1. la cartella --------------------------------------------------------------------------------------------------
if (-not $Cartella) {
    if ($Silenzioso) { Stop-Errore "manca la cartella da indicizzare" }
    Add-Type -AssemblyName System.Windows.Forms
    $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
    $dlg.Description = "Scegli la cartella di dati da indicizzare"
    $dlg.ShowNewFolderButton = $false
    $top = New-Object System.Windows.Forms.Form -Property @{ TopMost = $true }
    if ($dlg.ShowDialog($top) -ne [System.Windows.Forms.DialogResult]::OK) { Write-Host "Nessuna cartella scelta."; exit 0 }
    $Cartella = $dlg.SelectedPath
}
$Cartella = $Cartella.Trim('"').TrimEnd('\')
if (-not (Test-Path -LiteralPath $Cartella -PathType Container)) { Stop-Errore "cartella non trovata: $Cartella" }
$Cartella = (Resolve-Path -LiteralPath $Cartella).ProviderPath
Write-Titolo "Cartella da indicizzare: $Cartella"

# --- 2. Python e l'ambiente del programma (solo la prima volta) ------------------------------------------------------
function Find-Python {
    foreach ($c in @(@("py", "-3.12"), @("py", "-3.13"), @("py", "-3.11"), @("py", "-3"), @("python"), @("python3"))) {
        $exe = $c[0]; $args_ = @($c | Select-Object -Skip 1)
        if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
        try {
            $ok = & $exe @args_ -c "import sys; print(int(sys.version_info >= (3, 11)))" 2>$null
            if ($LASTEXITCODE -eq 0 -and "$ok".Trim() -eq "1") { return ,(@($exe) + $args_) }
        } catch { }
    }
    return $null
}

$stamp = Join-Path $Venv ".indexer-installato"
$pyproject = Join-Path $Root "pyproject.toml"
$firma = (Get-FileHash -LiteralPath $pyproject -Algorithm SHA256).Hash
$extra = "offline"
$haVettori = $false
if (Test-Path -LiteralPath $stamp) {
    $prima = Get-Content -LiteralPath $stamp -Raw
    $haVettori = $prima -match "offline-vectors"
}

if (-not (Test-Path -LiteralPath $Py)) {
    Write-Titolo "Primo avvio: preparo l'ambiente Python (una volta sola, qualche minuto)"
    $sys = Find-Python
    if (-not $sys) {
        Stop-Errore ("serve Python 3.11 o piu' recente. Installalo da https://www.python.org/downloads/ " +
                     "(spunta 'Add python.exe to PATH') oppure con: winget install Python.Python.3.12")
    }
    $exe = $sys[0]; $a = @($sys | Select-Object -Skip 1)
    & $exe @a -m venv "$Venv"
    if ($LASTEXITCODE -ne 0) { Stop-Errore "creazione dell'ambiente Python non riuscita" }
}

$vuoleVettori = $false
if ($Vettori) { $vuoleVettori = $true }
elseif ($SenzaVettori) { $vuoleVettori = $false }
else {
    Write-Host ""
    Write-Host "Ricerca semantica (vettori): trova anche i passaggi che dicono la stessa cosa con altre parole."
    Write-Host "Costa: la prima volta scarica un modello di circa 0,5 GB; l'indicizzazione e' piu' lenta (CPU)."
    Write-Host "Senza: ricerca per parole e radici (italiano, tedesco, inglese), veloce e gia' molto precisa."
    $vuoleVettori = Read-SiNo "Aggiungere la ricerca semantica?" $false
}
if ($vuoleVettori) { $extra = "offline,offline-vectors" }

$installa = -not (Test-Path -LiteralPath $stamp)
if (-not $installa) {
    $prima = Get-Content -LiteralPath $stamp -Raw
    $installa = ($prima -notmatch [regex]::Escape($firma)) -or ($vuoleVettori -and -not $haVettori)
    if ($haVettori) { $extra = "offline,offline-vectors" }
}
if ($installa) {
    Write-Titolo "Installo i componenti ($extra)"
    & $Py -m pip install --disable-pip-version-check -q --upgrade pip | Out-Null
    & $Py -m pip install --disable-pip-version-check -q -e "$($Root)[$extra]"
    if ($LASTEXITCODE -ne 0) { Stop-Errore "installazione dei componenti non riuscita (connessione a internet?)" }
    Set-Content -LiteralPath $stamp -Value "$firma $extra" -Encoding UTF8
}

# --- 3. programmi facoltativi ----------------------------------------------------------------------------------------
$ocr = & $Py -c "from indexer.offline.extract import ocr; print(ocr.languages() or '')" 2>$null
if (-not "$ocr".Trim()) {
    Write-Host ""
    Write-Host "Nota: Tesseract OCR non trovato. PDF scansionati e immagini saranno solo a catalogo (senza testo)." -ForegroundColor Yellow
    Write-Host "      Per leggerli: winget install UB-Mannheim.TesseractOCR  (poi rilancia: rilegge solo quelli)." -ForegroundColor Yellow
} else {
    Write-Host "OCR: Tesseract ($("$ocr".Trim()))"
}

# --- 4. l'indice -----------------------------------------------------------------------------------------------------
Write-Titolo "Indicizzazione (si puo' interrompere: rilanciando riprende da dove era arrivata)"
$argsIdx = @("-m", "indexer.offline", "indicizza", $Cartella, "--cartella-indici", $CartellaIndici)
if ($vuoleVettori) { $argsIdx += "--vettori" }
& $Py @argsIdx
if ($LASTEXITCODE -ne 0) { Stop-Errore "indicizzazione non completata (vedi i messaggi sopra)" }

$indice = & $Py -c "import sys; from pathlib import Path; from indexer.offline.cli import default_index_path; print(default_index_path(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()))" $Cartella $CartellaIndici
$indice = "$indice".Trim()
$nome = [System.IO.Path]::GetFileName($indice).Split(".")[0]
$guida = Join-Path (Split-Path -Parent $indice) "$nome.LEGGIMI-agent.md"

# --- 5. fase AI (facoltativa): letture dei rimandi e schede dei documenti con Claude ---------------------------------
$prec = & $Py -c "import sys; from indexer.offline import store; c = store.connect(sys.argv[1]); a = store.get_meta(c, 'ai') or {}; print(int(bool(a.get('rimandi'))), int(bool(a.get('sintesi'))))" $indice 2>$null
$giaAI = "$prec".Trim() -ne "" -and "$prec".Trim() -ne "0 0"
$vuoleRimandi = [bool]($Rimandi -or $AI)
$vuoleSintesi = [bool]($Sintesi -or $AI)
if (-not ($vuoleRimandi -or $vuoleSintesi) -and -not $SenzaAI -and -not $Silenzioso) {
    Write-Host ""
    Write-Host "Facoltativo: lettura con Claude (come in project-browser)." -ForegroundColor Cyan
    Write-Host " - Letture dei rimandi: le frasi che prendono il significato da un altro testo ('Idem c.s. ma DN 65',"
    Write-Host "   'come da offerta', 'va bene, procediamo con la seconda') vengono riscritte per intero e verificate"
    Write-Host "   sulle fonti, cosi' la ricerca le trova per quello che vogliono dire."
    Write-Host " - Schede dei documenti: sintesi, tipo, data, parti, importi, scadenze, codici e decisioni di ogni"
    Write-Host "   documento, ogni fatto verificato sulla frase e la pagina che lo afferma."
    Write-Host "ATTENZIONE: il testo dei documenti viene mandato a Claude (Anthropic). Usalo solo se i dati lo permettono." -ForegroundColor Yellow
    Write-Host "Usa l'abbonamento di Claude Code di questo PC (le chiamate contano nei suoi limiti d'uso); prima ti mostro"
    Write-Host "quanto lavoro c'e'. Si puo' interrompere: rilanciando riprende da dove era arrivata."
    if (Read-SiNo "Aggiungere letture dei rimandi e schede dei documenti?" $giaAI) { $vuoleRimandi = $true; $vuoleSintesi = $true }
}
if ($vuoleRimandi -or $vuoleSintesi) {
    $argsAI = @()
    if ($vuoleRimandi) { $argsAI += "--rimandi" }
    if ($vuoleSintesi) { $argsAI += "--sintesi" }
    $viaApi = "$env:INDEXER_RESOLVER_VIA".Trim().ToLower() -eq "api"
    if (-not $viaApi -and -not (Get-Command claude -ErrorAction SilentlyContinue)) {
        Write-Host ""
        Write-Host "Claude Code non trovato: la fase AI ha bisogno del comando 'claude' con il login fatto." -ForegroundColor Yellow
        Write-Host "Installalo da https://claude.com/claude-code, apri una volta 'claude' e accedi, poi rilancia." -ForegroundColor Yellow
    } else {
        if ($viaApi) {
            & $Py -c "import anthropic" 2>$null
            if ($LASTEXITCODE -ne 0) {
                & $Py -m pip install --disable-pip-version-check -q -e "$($Root)[offline-ai]"
            }
        }
        Write-Titolo "Fase AI: quanto lavoro c'e'"
        $stima = & $Py -m indexer.offline arricchisci $indice @argsAI --stima
        Write-Host ($stima -join "`n")
        $procedi = $true
        if (-not $Silenzioso) { $procedi = Read-SiNo "Procedere con la fase AI?" $true }
        if ($procedi) {
            Write-Titolo "Fase AI (Ctrl+C per fermarla: l'indice resta usabile, rilanciando riprende)"
            & $Py -m indexer.offline arricchisci $indice @argsAI
            if ($LASTEXITCODE -ne 0) { Write-Host "Fase AI non completata (vedi sopra): l'indice e' comunque pronto." -ForegroundColor Yellow }
        }
    }
}

Write-Titolo "Pronto"
Write-Host "File indice:       $indice"
Write-Host "Istruzioni agent:  $guida"

# --- 6. collegamento a Claude Code (facoltativo) ---------------------------------------------------------------------
$claude = Get-Command claude -ErrorAction SilentlyContinue
if ($claude -and -not $Silenzioso) {
    $slug = ($nome.ToLower() -replace "[^a-z0-9]+", "-").Trim("-")
    if ($slug.Length -gt 40) { $slug = $slug.Substring(0, 40) }
    if (Read-SiNo "Collegare l'indice a Claude Code come server MCP 'indice-$slug' (per tutti i progetti)?" $false) {
        & claude mcp remove --scope user "indice-$slug" 2>$null | Out-Null
        & claude mcp add --scope user "indice-$slug" -- "$Py" -m indexer.offline mcp "$indice"
        if ($LASTEXITCODE -eq 0) { Write-Host "Collegato: in Claude Code gli strumenti 'indice-$slug' sono disponibili." }
    }
}

if (-not $Silenzioso) {
    Start-Process explorer.exe -ArgumentList "/select,`"$indice`""
    Read-Host "Premi Invio per chiudere" | Out-Null
}
