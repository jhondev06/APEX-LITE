# Guia de segurança - APEX-Lite

## 1. Visão Geral

Este documento descreve estratégias para proteger o projeto APEX-Lite contra roubo de propriedade intelectual durante execução contínua (conforme configuração), incluindo proteção de código-fonte, modelos de ML e infraestrutura.

## 2. Proteção de Código Fonte

### 2.1 Obfuscação de Código
```bash
# Instalar PyArmor para obfuscação
pip install pyarmor

# Obfuscar código principal
pyarmor obfuscate --recursive --output dist/ apex_lite/
pyarmor obfuscate --recursive --output dist/ services/apex-lite/

# Gerar licença com expiração
pyarmor licenses --expired 2025-12-31 apex-lite-license
```

### 2.2 Compilação com Nuitka
```bash
# Instalar Nuitka
pip install nuitka

# Compilar para executável
nuitka --standalone --onefile services/apex-lite/shadow_control.py
nuitka --standalone --onefile services/apex-lite/signal_loop.py
```

### 2.3 Containerização Segura
```dockerfile
# Dockerfile multi-stage para reduzir superfície de ataque
FROM python:3.11-slim as builder
WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM python:3.11-slim
WORKDIR /app
COPY --from=builder /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY dist/ .
USER 1000:1000
CMD ["./shadow_control"]
```

## 3. Proteção de Modelos ML

### 3.1 Criptografia de Modelos
```python
# Script para criptografar modelos
import joblib
from cryptography.fernet import Fernet
import os

def encrypt_model(model_path, key_path):
    # Gerar chave de criptografia
    key = Fernet.generate_key()
    with open(key_path, 'wb') as key_file:
        key_file.write(key)
    
    # Criptografar modelo
    fernet = Fernet(key)
    with open(model_path, 'rb') as file:
        original = file.read()
    
    encrypted = fernet.encrypt(original)
    with open(f"{model_path}.encrypted", 'wb') as encrypted_file:
        encrypted_file.write(encrypted)
    
    # Remover modelo original
    os.remove(model_path)

# Uso
encrypt_model('artifacts/trend_expert.joblib', 'keys/model.key')
encrypt_model('artifacts/breakout_expert.joblib', 'keys/model.key')
encrypt_model('artifacts/gating_system.joblib', 'keys/model.key')
```

### 3.2 Carregamento Seguro de Modelos
```python
# Modificar carregamento de modelos
def load_encrypted_model(encrypted_path, key_path):
    with open(key_path, 'rb') as key_file:
        key = key_file.read()
    
    fernet = Fernet(key)
    with open(encrypted_path, 'rb') as encrypted_file:
        encrypted_data = encrypted_file.read()
    
    decrypted_data = fernet.decrypt(encrypted_data)
    return joblib.loads(decrypted_data)
```

### 3.3 Proteção de Parâmetros Críticos
```python
# Armazenar threshold crítico criptografado
THRESHOLD_ENCRYPTED = "gAAAAABh..."

def get_threshold():
    key = os.environ.get('APEX_KEY')
    if not key:
        raise ValueError("Chave de acesso não encontrada")
    
    fernet = Fernet(key.encode())
    return float(fernet.decrypt(THRESHOLD_ENCRYPTED.encode()).decode())
```

## 4. Deployment Seguro

### 4.1 VPS Privada Configuração
```bash
# Hardening inicial do servidor
sudo apt update && sudo apt upgrade -y
sudo apt install fail2ban ufw -y

# Configurar firewall
sudo ufw default deny incoming
sudo ufw default allow outgoing
sudo ufw allow ssh
sudo ufw allow 443/tcp  # HTTPS apenas
sudo ufw enable

# Configurar fail2ban
sudo systemctl enable fail2ban
sudo systemctl start fail2ban
```

### 4.2 SSH Hardening
```bash
# /etc/ssh/sshd_config
Port 2222  # Porta não padrão
PermitRootLogin no
PasswordAuthentication no
PubkeyAuthentication yes
MaxAuthTries 3
ClientAliveInterval 300
ClientAliveCountMax 2
```

### 4.3 Docker Seguro
```yaml
# docker-compose.yml
version: '3.8'
services:
  apex-lite:
    build: .
    restart: unless-stopped
    user: "1000:1000"
    read_only: true
    tmpfs:
      - /tmp:noexec,nosuid,size=100m
    volumes:
      - ./logs:/app/logs:rw
      - ./signals:/app/signals:rw
    environment:
      - APEX_KEY=${APEX_KEY}
    networks:
      - apex-network
    security_opt:
      - no-new-privileges:true
    cap_drop:
      - ALL
    cap_add:
      - NET_BIND_SERVICE

networks:
  apex-network:
    driver: bridge
    internal: true
```

## 5. Monitoramento de Segurança

### 5.1 Detecção de Intrusão
```bash
# Instalar AIDE (Advanced Intrusion Detection Environment)
sudo apt install aide -y
sudo aideinit
sudo mv /var/lib/aide/aide.db.new /var/lib/aide/aide.db

# Verificação diária
echo "0 2 * * * root /usr/bin/aide --check" | sudo tee -a /etc/crontab
```

### 5.2 Monitoramento de Logs
```python
# Script de monitoramento de acesso
import os
import time
from datetime import datetime
import requests

def monitor_access_logs():
    log_files = [
        '/var/log/auth.log',
        '/var/log/syslog',
        'logs/shadow.log'
    ]
    
    suspicious_patterns = [
        'Failed password',
        'Invalid user',
        'Connection closed by authenticating user',
        'model_path',
        'artifacts/',
        '.joblib'
    ]
    
    for log_file in log_files:
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                lines = f.readlines()[-100:]  # Últimas 100 linhas
                
                for line in lines:
                    for pattern in suspicious_patterns:
                        if pattern in line:
                            send_security_alert(f"Atividade suspeita: {line.strip()}")

def send_security_alert(message):
    # Enviar alerta via Telegram
    bot_token = os.environ.get('SECURITY_BOT_TOKEN')
    chat_id = os.environ.get('SECURITY_CHAT_ID')
    
    if bot_token and chat_id:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        data = {
            'chat_id': chat_id,
            'text': f" ALERTA DE SEGURANÇA APEX-LITE\n\n{message}\n\nTimestamp: {datetime.now()}"
        }
        requests.post(url, data=data)
```

### 5.3 Honeypot para Modelos
```python
# Criar arquivos falsos para detectar acesso não autorizado
import os
import time

def create_honeypot_models():
    honeypot_paths = [
        'artifacts/fake_model.joblib',
        'models/decoy_expert.pkl',
        'backup/model_backup.joblib'
    ]
    
    for path in honeypot_paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            f.write(b'HONEYPOT_MODEL_DO_NOT_ACCESS')
        
        # Monitorar acesso
        os.chmod(path, 0o644)

def monitor_honeypots():
    honeypot_paths = [
        'artifacts/fake_model.joblib',
        'models/decoy_expert.pkl',
        'backup/model_backup.joblib'
    ]
    
    for path in honeypot_paths:
        if os.path.exists(path):
            stat = os.stat(path)
            if time.time() - stat.st_atime < 300:  # Acessado nos últimos 5 min
                send_security_alert(f"HONEYPOT ACESSADO: {path}")
```

## 6. Backup e Recovery Seguros

### 6.1 Backup Criptografado
```bash
#!/bin/bash
# backup_secure.sh

BACKUP_DIR="/secure/backups"
DATE=$(date +%Y%m%d_%H%M%S)
ARCHIVE="apex_lite_$DATE.tar.gz"
ENCRYPTED="$ARCHIVE.gpg"

# Criar backup
tar -czf "$BACKUP_DIR/$ARCHIVE" \
    --exclude='*.log' \
    --exclude='__pycache__' \
    --exclude='.git' \
    apex_lite/ services/ artifacts/ configs/

# Criptografar backup
gpg --cipher-algo AES256 --compress-algo 1 --s2k-mode 3 \
    --s2k-digest-algo SHA512 --s2k-count 65536 \
    --symmetric --output "$BACKUP_DIR/$ENCRYPTED" \
    "$BACKUP_DIR/$ARCHIVE"

# Remover backup não criptografado
rm "$BACKUP_DIR/$ARCHIVE"

# Manter apenas últimos 7 backups
find "$BACKUP_DIR" -name "apex_lite_*.tar.gz.gpg" -mtime +7 -delete
```

### 6.2 Recovery Seguro
```bash
#!/bin/bash
# recovery_secure.sh

BACKUP_FILE="$1"
RECOVERY_DIR="/tmp/apex_recovery"

if [ -z "$BACKUP_FILE" ]; then
    echo "Uso: $0 <arquivo_backup.tar.gz.gpg>"
    exit 1
fi

# Descriptografar
gpg --decrypt "$BACKUP_FILE" > "/tmp/recovery.tar.gz"

# Extrair em diretório temporário
mkdir -p "$RECOVERY_DIR"
tar -xzf "/tmp/recovery.tar.gz" -C "$RECOVERY_DIR"

# Verificar integridade
if [ -f "$RECOVERY_DIR/artifacts/trend_expert.joblib.encrypted" ]; then
    echo " Backup válido encontrado"
else
    echo " Backup corrompido ou inválido"
    exit 1
fi

# Limpar arquivo temporário
rm "/tmp/recovery.tar.gz"
```

## 7. Configurações de Rede e Firewall

### 7.1 Iptables Avançado
```bash
#!/bin/bash
# firewall_rules.sh

# Limpar regras existentes
iptables -F
iptables -X
iptables -t nat -F
iptables -t nat -X

# Políticas padrão
iptables -P INPUT DROP
iptables -P FORWARD DROP
iptables -P OUTPUT ACCEPT

# Permitir loopback
iptables -A INPUT -i lo -j ACCEPT

# Permitir conexões estabelecidas
iptables -A INPUT -m state --state ESTABLISHED,RELATED -j ACCEPT

# SSH apenas de IPs específicos
iptables -A INPUT -p tcp --dport 2222 -s YOUR_IP_HERE -j ACCEPT

# Rate limiting para SSH
iptables -A INPUT -p tcp --dport 2222 -m recent --name ssh --set
iptables -A INPUT -p tcp --dport 2222 -m recent --name ssh --rcheck --seconds 60 --hitcount 4 -j DROP

# Bloquear tentativas de força bruta
iptables -A INPUT -p tcp --dport 2222 -m state --state NEW -m recent --set --name SSH
iptables -A INPUT -p tcp --dport 2222 -m state --state NEW -m recent --update --seconds 300 --hitcount 3 --name SSH -j DROP

# Log tentativas suspeitas
iptables -A INPUT -j LOG --log-prefix "FIREWALL-DROPPED: " --log-level 4
iptables -A INPUT -j DROP

# Salvar regras
iptables-save > /etc/iptables/rules.v4
```

### 7.2 Isolamento de Rede
```bash
# Criar namespace de rede isolado
sudo ip netns add apex-isolated
sudo ip link add veth0 type veth peer name veth1
sudo ip link set veth1 netns apex-isolated

# Configurar interface no namespace
sudo ip netns exec apex-isolated ip addr add 192.168.100.2/24 dev veth1
sudo ip netns exec apex-isolated ip link set veth1 up
sudo ip netns exec apex-isolated ip link set lo up

# Executar APEX no namespace isolado
sudo ip netns exec apex-isolated python services/apex-lite/shadow_control.py start
```

## 8. Rotação de Chaves e Tokens

### 8.1 Script de Rotação Automática
```python
# key_rotation.py
import os
import time
from cryptography.fernet import Fernet
import requests
from datetime import datetime, timedelta

class KeyRotationManager:
    def __init__(self):
        self.key_dir = 'keys/'
        self.backup_dir = 'keys/backup/'
        os.makedirs(self.key_dir, exist_ok=True)
        os.makedirs(self.backup_dir, exist_ok=True)
    
    def rotate_encryption_key(self):
        """Rotacionar chave de criptografia dos modelos"""
        current_key_path = f"{self.key_dir}/model.key"
        backup_key_path = f"{self.backup_dir}/model_{int(time.time())}.key"
        
        # Backup da chave atual
        if os.path.exists(current_key_path):
            os.rename(current_key_path, backup_key_path)
        
        # Gerar nova chave
        new_key = Fernet.generate_key()
        with open(current_key_path, 'wb') as f:
            f.write(new_key)
        
        # Re-criptografar modelos com nova chave
        self.reencrypt_models(backup_key_path, current_key_path)
        
        return new_key
    
    def rotate_telegram_token(self):
        """Rotacionar token do Telegram (manual)"""
        print("  ROTAÇÃO DE TOKEN TELEGRAM NECESSÁRIA")
        print("1. Acesse @BotFather no Telegram")
        print("2. Use /revoke para revogar token atual")
        print("3. Use /newtoken para gerar novo token")
        print("4. Atualize variável TELEGRAM_BOT_TOKEN")
    
    def reencrypt_models(self, old_key_path, new_key_path):
        """Re-criptografar modelos com nova chave"""
        with open(old_key_path, 'rb') as f:
            old_key = f.read()
        with open(new_key_path, 'rb') as f:
            new_key = f.read()
        
        old_fernet = Fernet(old_key)
        new_fernet = Fernet(new_key)
        
        model_files = [
            'artifacts/trend_expert.joblib.encrypted',
            'artifacts/breakout_expert.joblib.encrypted',
            'artifacts/gating_system.joblib.encrypted'
        ]
        
        for model_file in model_files:
            if os.path.exists(model_file):
                # Descriptografar com chave antiga
                with open(model_file, 'rb') as f:
                    encrypted_data = f.read()
                decrypted_data = old_fernet.decrypt(encrypted_data)
                
                # Criptografar com chave nova
                new_encrypted_data = new_fernet.encrypt(decrypted_data)
                with open(model_file, 'wb') as f:
                    f.write(new_encrypted_data)
    
    def schedule_rotation(self):
        """Agendar rotação automática (30 dias)"""
        last_rotation_file = f"{self.key_dir}/last_rotation.txt"
        
        if os.path.exists(last_rotation_file):
            with open(last_rotation_file, 'r') as f:
                last_rotation = datetime.fromisoformat(f.read().strip())
            
            if datetime.now() - last_rotation > timedelta(days=30):
                self.rotate_encryption_key()
                with open(last_rotation_file, 'w') as f:
                    f.write(datetime.now().isoformat())
        else:
            with open(last_rotation_file, 'w') as f:
                f.write(datetime.now().isoformat())

# Uso
if __name__ == "__main__":
    manager = KeyRotationManager()
    manager.schedule_rotation()
```

## 9. Auditoria e Compliance

### 9.1 Log de Auditoria
```python
# audit_logger.py
import json
import time
from datetime import datetime
import hashlib
import os

class AuditLogger:
    def __init__(self, log_file='logs/audit.log'):
        self.log_file = log_file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    def log_event(self, event_type, details, user='system'):
        """Registrar evento de auditoria"""
        timestamp = datetime.now().isoformat()
        event_id = hashlib.sha256(f"{timestamp}{event_type}{user}".encode()).hexdigest()[:16]
        
        audit_entry = {
            'event_id': event_id,
            'timestamp': timestamp,
            'event_type': event_type,
            'user': user,
            'details': details,
            'system_info': {
                'pid': os.getpid(),
                'hostname': os.uname().nodename
            }
        }
        
        with open(self.log_file, 'a') as f:
            f.write(json.dumps(audit_entry) + '\n')
    
    def log_model_access(self, model_name, operation):
        """Log específico para acesso a modelos"""
        self.log_event(
            'MODEL_ACCESS',
            {
                'model_name': model_name,
                'operation': operation,
                'file_hash': self.get_file_hash(f'artifacts/{model_name}')
            }
        )
    
    def log_signal_generation(self, signal_data):
        """Log para geração de sinais"""
        self.log_event(
            'SIGNAL_GENERATED',
            {
                'symbol': signal_data.get('symbol'),
                'signal_type': signal_data.get('signal'),
                'confidence': signal_data.get('confidence'),
                'timestamp': signal_data.get('timestamp')
            }
        )
    
    def get_file_hash(self, filepath):
        """Calcular hash do arquivo para integridade"""
        if not os.path.exists(filepath):
            return None
        
        with open(filepath, 'rb') as f:
            return hashlib.sha256(f.read()).hexdigest()

# Integrar no sistema principal
audit = AuditLogger()

# Exemplo de uso no shadow_control.py
def load_model_with_audit(model_name):
    audit.log_model_access(model_name, 'LOAD')
    # ... código de carregamento do modelo
    audit.log_model_access(model_name, 'LOADED')
```

### 9.2 Relatório de Compliance
```python
# compliance_report.py
import json
import os
from datetime import datetime, timedelta
from collections import defaultdict

class ComplianceReporter:
    def __init__(self, audit_log='logs/audit.log'):
        self.audit_log = audit_log
    
    def generate_security_report(self, days=30):
        """Gerar relatório de segurança dos últimos N dias"""
        cutoff_date = datetime.now() - timedelta(days=days)
        events = self.load_audit_events(cutoff_date)
        
        report = {
            'report_date': datetime.now().isoformat(),
            'period_days': days,
            'total_events': len(events),
            'event_summary': defaultdict(int),
            'model_access_summary': defaultdict(int),
            'security_incidents': [],
            'recommendations': []
        }
        
        for event in events:
            event_type = event.get('event_type')
            report['event_summary'][event_type] += 1
            
            if event_type == 'MODEL_ACCESS':
                model_name = event['details'].get('model_name')
                report['model_access_summary'][model_name] += 1
            
            # Detectar incidentes de segurança
            if self.is_security_incident(event):
                report['security_incidents'].append(event)
        
        # Gerar recomendações
        report['recommendations'] = self.generate_recommendations(report)
        
        return report
    
    def load_audit_events(self, cutoff_date):
        """Carregar eventos de auditoria"""
        events = []
        
        if not os.path.exists(self.audit_log):
            return events
        
        with open(self.audit_log, 'r') as f:
            for line in f:
                try:
                    event = json.loads(line.strip())
                    event_date = datetime.fromisoformat(event['timestamp'])
                    
                    if event_date >= cutoff_date:
                        events.append(event)
                except:
                    continue
        
        return events
    
    def is_security_incident(self, event):
        """Detectar se evento é incidente de segurança"""
        incident_patterns = [
            'HONEYPOT_ACCESSED',
            'UNAUTHORIZED_ACCESS',
            'MODEL_INTEGRITY_VIOLATION',
            'SUSPICIOUS_ACTIVITY'
        ]
        
        return event.get('event_type') in incident_patterns
    
    def generate_recommendations(self, report):
        """Gerar recomendações de segurança"""
        recommendations = []
        
        if report['security_incidents']:
            recommendations.append(" Incidentes de segurança detectados - revisar imediatamente")
        
        if report['model_access_summary']:
            total_access = sum(report['model_access_summary'].values())
            if total_access > 1000:  # Muitos acessos
                recommendations.append("  Alto volume de acesso a modelos - considerar rate limiting")
        
        if not report['event_summary'].get('KEY_ROTATION'):
            recommendations.append(" Rotação de chaves não detectada - agendar rotação")
        
        return recommendations

# Gerar relatório mensal
if __name__ == "__main__":
    reporter = ComplianceReporter()
    report = reporter.generate_security_report(30)
    
    with open(f"reports/security_report_{datetime.now().strftime('%Y%m%d')}.json", 'w') as f:
        json.dump(report, f, indent=2)
```

## 10. Checklist de Implementação

### 10.1 Pré-Deployment
- [ ] Código obfuscado com PyArmor
- [ ] Modelos criptografados com Fernet
- [ ] Dockerfile multi-stage configurado
- [ ] Chaves de criptografia geradas
- [ ] Honeypots criados
- [ ] Scripts de backup testados

### 10.2 Servidor/VPS
- [ ] Sistema operacional atualizado
- [ ] Firewall configurado (ufw/iptables)
- [ ] SSH hardening aplicado
- [ ] Fail2ban instalado e configurado
- [ ] AIDE configurado para detecção de intrusão
- [ ] Logs de auditoria habilitados

### 10.3 Aplicação
- [ ] Variáveis de ambiente configuradas
- [ ] Tokens e chaves em local seguro
- [ ] Monitoramento de logs implementado
- [ ] Alertas de segurança configurados
- [ ] Rotação de chaves agendada
- [ ] Backup automático funcionando

### 10.4 Monitoramento
- [ ] Dashboard de segurança configurado
- [ ] Alertas Telegram funcionando
- [ ] Relatórios de compliance agendados
- [ ] Testes de penetração realizados
- [ ] Plano de resposta a incidentes definido

## 11. Comandos de Emergência

### 11.1 Shutdown de Emergência
```bash
# Parar sistema imediatamente
sudo systemctl stop apex-lite
docker-compose down
pkill -f shadow_control

# Bloquear todo tráfego
sudo iptables -P INPUT DROP
sudo iptables -P OUTPUT DROP
```

### 11.2 Investigação de Incidente
```bash
# Verificar logs de acesso
sudo tail -f /var/log/auth.log
sudo tail -f logs/audit.log

# Verificar processos suspeitos
ps aux | grep -E '(python|model|apex)'
netstat -tulpn | grep LISTEN

# Verificar integridade dos arquivos
sudo aide --check
find artifacts/ -name "*.joblib*" -exec sha256sum {} \;
```

### 11.3 Recovery Rápido
```bash
# Restaurar do backup mais recente
./recovery_secure.sh /secure/backups/apex_lite_latest.tar.gz.gpg

# Recriar chaves se comprometidas
python key_rotation.py --force-rotation

# Reiniciar com nova configuração
docker-compose up -d --force-recreate
```

## 12. Contatos de Emergência

- **Administrador do Sistema**: [SEU_CONTATO]
- **Provedor VPS**: [CONTATO_PROVEDOR]
- **Backup de Emergência**: [LOCALIZAÇÃO_BACKUP]
- **Telegram de Alertas**: [BOT_EMERGENCIA]

---

** IMPORTANTE**: Este documento contém informações sensíveis de segurança. Mantenha-o em local seguro e atualize regularmente conforme as ameaças evoluem.

** Última Atualização**: Janeiro 2025
** Próxima Revisão**: Março 2025