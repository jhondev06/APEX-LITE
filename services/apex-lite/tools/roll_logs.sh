#!/usr/bin/env bash
# APEX-Lite Log Rotation
# Rotaciona logs para evitar crescimento excessivo

set -euo pipefail

LOG_DIR="logs"
MAX_SIZE_MB=50
MAX_FILES=5

echo "Iniciando rotação de logs..."

# Criar diretório de logs se não existir
mkdir -p "$LOG_DIR"

# Função para rotacionar um arquivo de log
rotate_log() {
    local logfile="$1"
    local basename=$(basename "$logfile" .log)
    
    if [[ ! -f "$logfile" ]]; then
        return 0
    fi
    
    # Verificar tamanho do arquivo (em MB)
    local size_mb=$(du -m "$logfile" | cut -f1)
    
    if [[ $size_mb -gt $MAX_SIZE_MB ]]; then
        echo "Rotacionando $logfile (${size_mb}MB > ${MAX_SIZE_MB}MB)"
        
        # Rotacionar arquivos existentes
        for i in $(seq $((MAX_FILES-1)) -1 1); do
            local old_file="${LOG_DIR}/${basename}.${i}.log"
            local new_file="${LOG_DIR}/${basename}.$((i+1)).log"
            
            if [[ -f "$old_file" ]]; then
                mv "$old_file" "$new_file"
            fi
        done
        
        # Mover arquivo atual para .1
        mv "$logfile" "${LOG_DIR}/${basename}.1.log"
        
        # Criar novo arquivo vazio
        touch "$logfile"
        
        echo "$logfile rotacionado"
    else
        echo "$logfile OK (${size_mb}MB)"
    fi
}

# Rotacionar logs principais
for logfile in "$LOG_DIR"/*.log; do
    if [[ -f "$logfile" ]]; then
        rotate_log "$logfile"
    fi
done

# Remover arquivos muito antigos
echo "Removendo logs antigos..."
find "$LOG_DIR" -name "*.log" -type f -mtime +30 -delete 2>/dev/null || true

echo "Rotação de logs concluída"