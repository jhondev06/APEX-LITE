# Guia de Deployment Render.com - APEX-Lite (Gratuito)

##  Foco: Passos 1 e 2 Críticos de Segurança

Este guia implementa **obfuscação de código** e **criptografia de modelos** no Render.com gratuito, priorizando proteção essencial com orçamento zero.

---

##  Pré-requisitos

- Conta gratuita no [Render.com](https://render.com)
- Repositório GitHub com APEX-Lite
- Python 3.11+ instalado localmente
- Render CLI (opcional)

---

##  Passo 1: Obfuscação de Código (PyArmor)

### 1.1 Instalação Local
```bash
# Instalar PyArmor
pip install pyarmor

# Verificar instalação
pyarmor --version
```

### 1.2 Script de Obfuscação Automatizada
Crie `scripts/obfuscate_for_render.py`:

```python
#!/usr/bin/env python3
"""
Script de obfuscação otimizado para Render.com gratuito
"""
import os
import shutil
import subprocess
from pathlib import Path

def obfuscate_apex_lite():
    """Obfuscar código APEX-Lite para deployment seguro"""
    
    # Diretórios
    source_dir = "services/apex-lite"
    output_dir = "dist/apex-lite-obfuscated"
    
    # Limpar diretório de saída
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(" Iniciando obfuscação para Render.com...")
    
    # Arquivos críticos para obfuscar
    critical_files = [
        "shadow_control.py",
        "signal_loop.py",
        "run_apex_pipeline.py"
    ]
    
    for file in critical_files:
        file_path = os.path.join(source_dir, file)
        if os.path.exists(file_path):
            print(f" Obfuscando {file}...")
            
            # Comando PyArmor otimizado para Render
            cmd = [
                "pyarmor", "obfuscate",
                "--output", output_dir,
                "--restrict", "0",  # Sem restrições para Render
                "--bootstrap", "3",  # Bootstrap otimizado
                file_path
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            if result.returncode == 0:
                print(f" {file} obfuscado com sucesso")
            else:
                print(f" Erro ao obfuscar {file}: {result.stderr}")
    
    # Copiar arquivos não-Python
    copy_non_python_files(source_dir, output_dir)
    
    print(f" Obfuscação concluída! Arquivos em: {output_dir}")

def copy_non_python_files(source, dest):
    """Copiar arquivos de configuração e dados"""
    files_to_copy = [
        "requirements.txt",
        "configs/",
        "README.md"
    ]
    
    for item in files_to_copy:
        src_path = os.path.join(source, item)
        dest_path = os.path.join(dest, item)
        
        if os.path.exists(src_path):
            if os.path.isdir(src_path):
                shutil.copytree(src_path, dest_path, dirs_exist_ok=True)
            else:
                os.makedirs(os.path.dirname(dest_path), exist_ok=True)
                shutil.copy2(src_path, dest_path)
            print(f" Copiado: {item}")

if __name__ == "__main__":
    obfuscate_apex_lite()
```

### 1.3 Executar Obfuscação
```bash
# Executar script de obfuscação
cd C:\Users\JHON-PC\Desktop\APEX
python scripts/obfuscate_for_render.py
```

---

##  Passo 2: Criptografia de Modelos ML

### 2.1 Script de Criptografia Render-Ready
Crie `scripts/encrypt_models_render.py`:

```python
#!/usr/bin/env python3
"""
Criptografia de modelos otimizada para Render.com
"""
import os
import joblib
from cryptography.fernet import Fernet
import base64
import json
from datetime import datetime

class RenderModelEncryption:
    def __init__(self):
        self.models_dir = "artifacts"
        self.encrypted_dir = "dist/encrypted_models"
        self.key_file = "model_encryption.key"
        
        os.makedirs(self.encrypted_dir, exist_ok=True)
    
    def generate_render_key(self):
        """Gerar chave compatível com variáveis de ambiente Render"""
        key = Fernet.generate_key()
        
        # Salvar chave localmente (para desenvolvimento)
        with open(self.key_file, 'wb') as f:
            f.write(key)
        
        # Converter para string base64 (para Render env var)
        key_str = base64.b64encode(key).decode('utf-8')
        
        print(f" Chave gerada!")
        print(f" Adicione no Render como variável de ambiente:")
        print(f"   APEX_MODEL_KEY={key_str}")
        
        return key
    
    def encrypt_models(self):
        """Criptografar todos os modelos ML"""
        
        # Gerar ou carregar chave
        if os.path.exists(self.key_file):
            with open(self.key_file, 'rb') as f:
                key = f.read()
        else:
            key = self.generate_render_key()
        
        fernet = Fernet(key)
        
        # Modelos para criptografar
        model_files = [
            "trend_expert.joblib",
            "breakout_expert.joblib", 
            "gating_system.joblib"
        ]
        
        encrypted_manifest = {
            "encrypted_at": datetime.now().isoformat(),
            "models": {},
            "threshold_encrypted": None
        }
        
        for model_file in model_files:
            model_path = os.path.join(self.models_dir, model_file)
            
            if os.path.exists(model_path):
                print(f" Criptografando {model_file}...")
                
                # Ler modelo
                with open(model_path, 'rb') as f:
                    model_data = f.read()
                
                # Criptografar
                encrypted_data = fernet.encrypt(model_data)
                
                # Salvar modelo criptografado
                encrypted_path = os.path.join(self.encrypted_dir, f"{model_file}.enc")
                with open(encrypted_path, 'wb') as f:
                    f.write(encrypted_data)
                
                # Adicionar ao manifesto
                encrypted_manifest["models"][model_file] = {
                    "encrypted_file": f"{model_file}.enc",
                    "original_size": len(model_data),
                    "encrypted_size": len(encrypted_data)
                }
                
                print(f" {model_file} criptografado ({len(encrypted_data)} bytes)")
        
        # Criptografar threshold crítico (τ=0.510)
        threshold_data = "0.510".encode()
        encrypted_threshold = fernet.encrypt(threshold_data)
        encrypted_manifest["threshold_encrypted"] = base64.b64encode(encrypted_threshold).decode()
        
        # Salvar manifesto
        manifest_path = os.path.join(self.encrypted_dir, "manifest.json")
        with open(manifest_path, 'w') as f:
            json.dump(encrypted_manifest, f, indent=2)
        
        print(f" Manifesto salvo: {manifest_path}")
        print(f" Criptografia concluída! Modelos em: {self.encrypted_dir}")
    
    def create_loader_script(self):
        """Criar script para carregar modelos no Render"""
        loader_script = '''
#!/usr/bin/env python3
"""
Carregador de modelos criptografados para Render.com
"""
import os
import json
import base64
import joblib
from cryptography.fernet import Fernet
from io import BytesIO

class RenderModelLoader:
    def __init__(self):
        self.encrypted_dir = "encrypted_models"
        self.key = self._get_encryption_key()
        self.fernet = Fernet(self.key) if self.key else None
        self.manifest = self._load_manifest()
    
    def _get_encryption_key(self):
        """Obter chave de criptografia das variáveis de ambiente"""
        key_b64 = os.environ.get('APEX_MODEL_KEY')
        if not key_b64:
            raise ValueError(" APEX_MODEL_KEY não encontrada nas variáveis de ambiente")
        
        try:
            return base64.b64decode(key_b64.encode())
        except Exception as e:
            raise ValueError(f" Erro ao decodificar chave: {e}")
    
    def _load_manifest(self):
        """Carregar manifesto de modelos criptografados"""
        manifest_path = os.path.join(self.encrypted_dir, "manifest.json")
        
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f" Manifesto não encontrado: {manifest_path}")
        
        with open(manifest_path, 'r') as f:
            return json.load(f)
    
    def load_model(self, model_name):
        """Carregar modelo específico"""
        if not self.fernet:
            raise ValueError(" Fernet não inicializado")
        
        if model_name not in self.manifest["models"]:
            raise ValueError(f" Modelo não encontrado: {model_name}")
        
        model_info = self.manifest["models"][model_name]
        encrypted_file = model_info["encrypted_file"]
        encrypted_path = os.path.join(self.encrypted_dir, encrypted_file)
        
        # Ler dados criptografados
        with open(encrypted_path, 'rb') as f:
            encrypted_data = f.read()
        
        # Descriptografar
        decrypted_data = self.fernet.decrypt(encrypted_data)
        
        # Carregar modelo do bytes
        model = joblib.load(BytesIO(decrypted_data))
        
        print(f" Modelo carregado: {model_name}")
        return model
    
    def get_threshold(self):
        """Obter threshold crítico descriptografado"""
        if not self.fernet:
            raise ValueError(" Fernet não inicializado")
        
        encrypted_threshold_b64 = self.manifest.get("threshold_encrypted")
        if not encrypted_threshold_b64:
            raise ValueError(" Threshold criptografado não encontrado")
        
        encrypted_threshold = base64.b64decode(encrypted_threshold_b64)
        decrypted_threshold = self.fernet.decrypt(encrypted_threshold)
        
        return float(decrypted_threshold.decode())
    
    def load_all_models(self):
        """Carregar todos os modelos"""
        models = {}
        
        for model_name in self.manifest["models"]:
            models[model_name.replace('.joblib', '')] = self.load_model(model_name)
        
        return models

# Instância global para uso no APEX-Lite
model_loader = RenderModelLoader()

# Funções de conveniência
def load_trend_expert():
    return model_loader.load_model("trend_expert.joblib")

def load_breakout_expert():
    return model_loader.load_model("breakout_expert.joblib")

def load_gating_system():
    return model_loader.load_model("gating_system.joblib")

def get_optimized_threshold():
    return model_loader.get_threshold()
'''
        
        loader_path = os.path.join(self.encrypted_dir, "model_loader.py")
        with open(loader_path, 'w') as f:
            f.write(loader_script)
        
        print(f" Script carregador criado: {loader_path}")

if __name__ == "__main__":
    encryptor = RenderModelEncryption()
    encryptor.encrypt_models()
    encryptor.create_loader_script()
```

### 2.2 Executar Criptografia
```bash
# Instalar dependência
pip install cryptography

# Executar criptografia
python scripts/encrypt_models_render.py
```

---

##  Passo 3: Dockerfile Otimizado para Render Gratuito

Crie `Dockerfile.render`:

```dockerfile
# Dockerfile otimizado para Render.com gratuito
FROM python:3.11-slim

# Metadados
LABEL maintainer="APEX-Lite"
LABEL version="1.0-render"

# Variáveis de ambiente
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Diretório de trabalho
WORKDIR /app

# Instalar dependências do sistema (mínimas)
RUN apt-get update && apt-get install -y \
    --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Copiar requirements primeiro (cache Docker)
COPY requirements.txt .

# Instalar dependências Python
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código obfuscado
COPY dist/apex-lite-obfuscated/ ./apex-lite/

# Copiar modelos criptografados
COPY dist/encrypted_models/ ./encrypted_models/

# Copiar configurações
COPY configs/ ./configs/

# Criar diretórios necessários
RUN mkdir -p logs signals data

# Usuário não-root (segurança)
RUN useradd -m -u 1000 apex && chown -R apex:apex /app
USER apex

# Porta para Render
EXPOSE 10000

# Comando de inicialização
CMD ["python", "apex-lite/shadow_control.py", "start", "--render-mode"]
```

---

##  Passo 4: Configuração Render.com

### 4.1 Arquivo render.yaml
Crie `render.yaml`:

```yaml
services:
  - type: web
    name: apex-lite-secure
    env: python
    plan: free
    buildCommand: |
      python scripts/obfuscate_for_render.py &&
      python scripts/encrypt_models_render.py &&
      pip install -r requirements.txt
    startCommand: python apex-lite/shadow_control.py start --render-mode
    envVars:
      - key: APEX_MODEL_KEY
        sync: false  # Definir manualmente no dashboard
      - key: TELEGRAM_BOT_TOKEN
        sync: false
      - key: TELEGRAM_CHAT_ID
        sync: false
      - key: RENDER_MODE
        value: "true"
      - key: PYTHONUNBUFFERED
        value: "1"
    healthCheckPath: /health
    disk:
      name: apex-data
      mountPath: /app/data
      sizeGB: 1  # Máximo gratuito
```

### 4.2 Script de Health Check
Crie `apex-lite/health_check.py`:

```python
#!/usr/bin/env python3
"""
Health check endpoint para Render.com
"""
from http.server import HTTPServer, BaseHTTPRequestHandler
import json
import os
from datetime import datetime

class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/health':
            self.send_response(200)
            self.send_header('Content-type', 'application/json')
            self.end_headers()
            
            health_data = {
                'status': 'healthy',
                'timestamp': datetime.now().isoformat(),
                'service': 'apex-lite',
                'version': '1.0-render',
                'encrypted_models': os.path.exists('encrypted_models/manifest.json'),
                'environment': 'render-free'
            }
            
            self.wfile.write(json.dumps(health_data).encode())
        else:
            self.send_response(404)
            self.end_headers()
    
    def log_message(self, format, *args):
        # Suprimir logs HTTP para economizar recursos
        pass

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 10000))
    server = HTTPServer(('0.0.0.0', port), HealthHandler)
    print(f" Health check rodando na porta {port}")
    server.serve_forever()
```

---

##  Passo 5: Deploy no Render

### 5.1 Preparação do Repositório
```bash
# Adicionar arquivos ao Git
git add .
git commit -m "feat: Render deployment com obfuscação e criptografia"
git push origin main
```

### 5.2 Configuração no Dashboard Render

1. **Conectar Repositório:**
   - Acesse [render.com/dashboard](https://render.com/dashboard)
   - Clique "New +" → "Web Service"
   - Conecte seu repositório GitHub

2. **Configurações do Serviço:**
   ```
   Name: apex-lite-secure
   Environment: Python 3
   Build Command: python scripts/obfuscate_for_render.py && python scripts/encrypt_models_render.py && pip install -r requirements.txt
   Start Command: python apex-lite/shadow_control.py start --render-mode
   ```

3. **Variáveis de Ambiente:**
   ```
   APEX_MODEL_KEY=<chave_gerada_pelo_script>
   TELEGRAM_BOT_TOKEN=<seu_token>
   TELEGRAM_CHAT_ID=<seu_chat_id>
   RENDER_MODE=true
   PYTHONUNBUFFERED=1
   ```

### 5.3 Verificação do Deploy
```bash
# Verificar health check
curl https://apex-lite-secure.onrender.com/health

# Verificar logs
# (Acessar via dashboard Render)
```

---

##  Passo 6: Monitoramento Gratuito

### 6.1 Script de Monitoramento Básico
Crie `scripts/render_monitor.py`:

```python
#!/usr/bin/env python3
"""
Monitoramento básico para Render.com gratuito
"""
import requests
import time
import os
from datetime import datetime

def check_service_health():
    """Verificar saúde do serviço"""
    service_url = os.environ.get('RENDER_SERVICE_URL', 'https://apex-lite-secure.onrender.com')
    
    try:
        response = requests.get(f"{service_url}/health", timeout=30)
        
        if response.status_code == 200:
            health_data = response.json()
            print(f" Serviço saudável: {health_data['timestamp']}")
            return True
        else:
            print(f"  Status HTTP: {response.status_code}")
            return False
            
    except requests.exceptions.RequestException as e:
        print(f" Erro de conexão: {e}")
        return False

def send_telegram_alert(message):
    """Enviar alerta via Telegram"""
    bot_token = os.environ.get('TELEGRAM_BOT_TOKEN')
    chat_id = os.environ.get('TELEGRAM_CHAT_ID')
    
    if bot_token and chat_id:
        url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        data = {
            'chat_id': chat_id,
            'text': f" APEX-Lite Render Alert\n\n{message}\n\nTime: {datetime.now()}"
        }
        
        try:
            requests.post(url, data=data, timeout=10)
            print(f" Alerta enviado: {message}")
        except:
            print(f" Falha ao enviar alerta")

def monitor_loop():
    """Loop de monitoramento"""
    consecutive_failures = 0
    
    while True:
        if check_service_health():
            consecutive_failures = 0
        else:
            consecutive_failures += 1
            
            if consecutive_failures >= 3:
                send_telegram_alert(f"Serviço indisponível há {consecutive_failures} verificações")
                consecutive_failures = 0  # Reset para evitar spam
        
        time.sleep(300)  # Verificar a cada 5 minutos

if __name__ == '__main__':
    print(" Iniciando monitoramento Render...")
    monitor_loop()
```

---

##  Passo 7: Backup Simples (GitHub)

### 7.1 Script de Backup Automatizado
Crie `scripts/github_backup.py`:

```python
#!/usr/bin/env python3
"""
Backup automático usando GitHub como storage gratuito
"""
import os
import json
import subprocess
from datetime import datetime
import shutil

def create_backup_branch():
    """Criar branch de backup com timestamp"""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    backup_branch = f"backup/render_{timestamp}"
    
    try:
        # Criar nova branch
        subprocess.run(['git', 'checkout', '-b', backup_branch], check=True)
        
        # Adicionar arquivos de backup
        backup_data = {
            'backup_date': datetime.now().isoformat(),
            'environment': 'render-free',
            'models_encrypted': True,
            'code_obfuscated': True,
            'service_status': 'active'
        }
        
        with open('backup_manifest.json', 'w') as f:
            json.dump(backup_data, f, indent=2)
        
        # Commit backup
        subprocess.run(['git', 'add', '.'], check=True)
        subprocess.run(['git', 'commit', '-m', f'backup: Render deployment {timestamp}'], check=True)
        subprocess.run(['git', 'push', 'origin', backup_branch], check=True)
        
        print(f" Backup criado: {backup_branch}")
        
        # Voltar para main
        subprocess.run(['git', 'checkout', 'main'], check=True)
        
        return backup_branch
        
    except subprocess.CalledProcessError as e:
        print(f" Erro no backup: {e}")
        return None

def cleanup_old_backups():
    """Limpar backups antigos (manter últimos 5)"""
    try:
        # Listar branches de backup
        result = subprocess.run(['git', 'branch', '-r'], capture_output=True, text=True)
        backup_branches = [line.strip() for line in result.stdout.split('\n') 
                          if 'backup/render_' in line]
        
        # Ordenar por data (mais antigos primeiro)
        backup_branches.sort()
        
        # Deletar se mais de 5
        if len(backup_branches) > 5:
            for branch in backup_branches[:-5]:
                branch_name = branch.replace('origin/', '')
                subprocess.run(['git', 'push', 'origin', '--delete', branch_name])
                print(f"  Backup removido: {branch_name}")
                
    except Exception as e:
        print(f"  Erro na limpeza: {e}")

if __name__ == '__main__':
    print(" Iniciando backup GitHub...")
    backup_branch = create_backup_branch()
    
    if backup_branch:
        cleanup_old_backups()
        print(f" Backup concluído: {backup_branch}")
```

---

##  Passo 8: Comandos Render CLI

### 8.1 Instalação Render CLI
```bash
# Instalar Render CLI
npm install -g @render/cli

# Login
render login
```

### 8.2 Comandos Úteis
```bash
# Listar serviços
render services list

# Ver logs em tempo real
render logs -f apex-lite-secure

# Redeploy manual
render deploy apex-lite-secure

# Ver status do serviço
render services get apex-lite-secure

# Configurar variável de ambiente
render env set APEX_MODEL_KEY="sua_chave_aqui" --service apex-lite-secure
```

---

##  Limitações Render Gratuito

### 8.3 Restrições Conhecidas
- **CPU**: 0.1 CPU (compartilhado)
- **RAM**: 512MB máximo
- **Storage**: 1GB disco persistente
- **Sleep**: Serviço "dorme" após 15min inativo
- **Build Time**: 15 minutos máximo
- **Bandwidth**: 100GB/mês

### 8.4 Workarounds
```python
# Otimizações para tier gratuito

# 1. Reduzir uso de memória
import gc
import psutil

def optimize_memory():
    """Otimizar uso de memória"""
    gc.collect()
    process = psutil.Process()
    memory_mb = process.memory_info().rss / 1024 / 1024
    
    if memory_mb > 400:  # 400MB limite
        print(f"  Uso de memória alto: {memory_mb:.1f}MB")
        # Implementar limpeza adicional

# 2. Keep-alive para evitar sleep
import requests
import threading
import time

def keep_alive_ping():
    """Ping periódico para evitar sleep"""
    service_url = os.environ.get('RENDER_SERVICE_URL')
    
    while True:
        try:
            requests.get(f"{service_url}/health", timeout=5)
            time.sleep(840)  # 14 minutos
        except:
            time.sleep(60)  # Retry em 1 minuto

# Iniciar keep-alive em thread separada
if os.environ.get('RENDER_MODE') == 'true':
    threading.Thread(target=keep_alive_ping, daemon=True).start()
```

---

##  Checklist de Deploy

###  Pré-Deploy
- [ ] Código obfuscado com PyArmor
- [ ] Modelos criptografados com Fernet
- [ ] Chave de criptografia gerada
- [ ] Dockerfile.render criado
- [ ] render.yaml configurado
- [ ] Health check implementado
- [ ] Variáveis de ambiente preparadas

###  Deploy
- [ ] Repositório GitHub atualizado
- [ ] Serviço Render criado
- [ ] Variáveis de ambiente configuradas
- [ ] Build executado com sucesso
- [ ] Health check respondendo
- [ ] Logs sem erros críticos

###  Pós-Deploy
- [ ] Monitoramento ativo
- [ ] Backup automático configurado
- [ ] Alertas Telegram funcionando
- [ ] Performance dentro dos limites
- [ ] Documentação atualizada

---

## Troubleshooting

### Problemas Comuns

**1. Build Timeout (15min)**
```bash
# Solução: Otimizar build
# - Usar cache Docker
# - Reduzir dependências
# - Build local + push imagem
```

**2. Memória Insuficiente**
```python
# Solução: Otimizar código
import gc

# Limpar memória após operações pesadas
def heavy_operation():
    # ... código pesado
    gc.collect()  # Forçar garbage collection
```

**3. Serviço "Dormindo"**
```python
# Solução: Keep-alive automático
# (Ver seção 8.4 Workarounds)
```

**4. Modelos Não Carregam**
```bash
# Verificar variável de ambiente
echo $APEX_MODEL_KEY

# Verificar arquivos criptografados
ls -la encrypted_models/
```

---

##  Custos e Upgrade

### Render Gratuito vs Pago

| Recurso | Gratuito | Starter ($7/mês) |
|---------|----------|-------------------|
| CPU | 0.1 shared | 0.5 dedicated |
| RAM | 512MB | 512MB |
| Sleep | Sim (15min) | Não |
| Build Time | 15min | 20min |
| Custom Domain | Não | Sim |

### Quando Fazer Upgrade
- Sinais perdidos por sleep
- Performance insuficiente
- Necessidade de domínio customizado
- Monitoramento contínuo conforme necessidade

---

##  Próximos Passos

1. **Implementar obfuscação** (Passo 1)
2. **Criptografar modelos** (Passo 2)
3. **Deploy no Render** (Passos 3-5)
4. **Configurar monitoramento** (Passo 6)
5. **Testar backup** (Passo 7)
6. **Monitorar performance** (1 semana)
7. **Avaliar upgrade** (quando receber salário)

---

** Segurança Implementada:**
-  Código obfuscado (PyArmor)
-  Modelos criptografados (Fernet)
-  Chaves em variáveis de ambiente
-  Threshold crítico protegido
-  Backup seguro (GitHub)
-  Monitoramento básico

** Custo Total: R$ 0,00**

---

*Última atualização: Janeiro 2025*
*Versão: 1.0-render-free*