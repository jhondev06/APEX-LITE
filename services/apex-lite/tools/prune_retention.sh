#!/usr/bin/env bash
# APEX-Lite Retention Pruning
# Remove arquivos antigos conforme políticas de retenção

set -euo pipefail

echo "Iniciando limpeza de retenção..."

# Configurações de retenção (em dias)
SIGNALS_RETENTION=7      # Sinais: 7 dias
LOGS_RETENTION=30        # Logs: 30 dias
ARTIFACTS_RETENTION=90   # Artefatos: 90 dias
TEMP_RETENTION=1         # Temporários: 1 dia

# Função para limpar diretório
prune_directory() {
    local dir="$1"
    local retention_days="$2"
    local pattern="$3"
    local description="$4"
    
    if [[ ! -d "$dir" ]]; then
        echo "Diretório não encontrado: $dir"
        return 0
    fi
    
    echo "Limpando $description em $dir (>${retention_days}d)..."
    
    local count=0
    while IFS= read -r -d '' file; do
        rm -f "$file"
        ((count++))
    done < <(find "$dir" -name "$pattern" -type f -mtime +$retention_days -print0 2>/dev/null)
    
    if [[ $count -gt 0 ]]; then
        echo "Removidos $count arquivos de $description"
    else
        echo "Nenhum arquivo antigo encontrado em $description"
    fi
}

# Limpar sinais antigos
prune_directory "signals/outbox" $SIGNALS_RETENTION "*.jsonl" "sinais"

# Limpar logs antigos (exceto o atual)
prune_directory "logs" $LOGS_RETENTION "*.log.*" "logs rotacionados"

# Limpar artefatos temporários
prune_directory "artifacts" $ARTIFACTS_RETENTION "*_temp_*" "artefatos temporários"
prune_directory "artifacts" $ARTIFACTS_RETENTION "*.tmp" "arquivos temporários"

# Limpar arquivos de cache Python
echo "Limpando cache Python..."
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find . -name "*.pyc" -type f -delete 2>/dev/null || true
find . -name "*.pyo" -type f -delete 2>/dev/null || true

# Limpar arquivos temporários do sistema
prune_directory "." $TEMP_RETENTION "*.tmp" "temporários do sistema"
prune_directory "." $TEMP_RETENTION "*.temp" "temporários do sistema"
prune_directory "." $TEMP_RETENTION "*~" "backups temporários"

# Estatísticas finais
echo "Estatísticas pós-limpeza:"
echo "   Sinais: $(find signals/outbox -name '*.jsonl' 2>/dev/null | wc -l) arquivos"
echo "   Logs: $(find logs -name '*.log*' 2>/dev/null | wc -l) arquivos"
echo "   Artefatos: $(find artifacts -name '*' -type f 2>/dev/null | wc -l) arquivos"

# Verificar espaço em disco
if command -v df >/dev/null 2>&1; then
    echo "Espaço em disco:"
    df -h . | tail -1 | awk '{print "   Usado: " $3 " / " $2 " (" $5 ")"}'
fi

echo "Limpeza de retenção concluída"