#!/usr/bin/env python3
"""
APEX-Lite Shadow Control

Script de controle para o sistema Shadow Signals:
- Start: Inicia shadow signals em background
- Stop: Para shadow signals
- Status: Verifica status do sistema
- Audit: Executa auditoria EV
- Isolation: Verifica isolamento

Usage:
    python shadow_control.py start
    python shadow_control.py stop
    python shadow_control.py status
    python shadow_control.py audit
    python shadow_control.py isolation
"""

import argparse
import subprocess
import sys
import os
import json
import time
from pathlib import Path

class ShadowControl:
    def __init__(self):
        self.base_dir = Path(__file__).parent
        self.logs_dir = self.base_dir / "logs"
        self.signals_dir = self.base_dir / "signals" / "outbox"
        self.artifacts_dir = self.base_dir / "artifacts"
        self.pid_file = self.logs_dir / "shadow.pid"
        self.log_file = self.logs_dir / "shadow.log"
        
        # Criar diretórios se não existirem
        self.logs_dir.mkdir(exist_ok=True)
        self.signals_dir.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir.mkdir(exist_ok=True)
    
    def is_running(self) -> bool:
        """Verifica se shadow signals está rodando."""
        if not self.pid_file.exists():
            return False
        
        try:
            with open(self.pid_file, 'r') as f:
                pid = int(f.read().strip())
            
            # Verificar se processo existe (Windows/Unix compatible)
            if os.name == 'nt':  # Windows
                result = subprocess.run(['tasklist', '/FI', f'PID eq {pid}'], 
                                      capture_output=True, text=True)
                return str(pid) in result.stdout
            else:  # Unix/Linux
                try:
                    os.kill(pid, 0)
                    return True
                except OSError:
                    return False
        except (ValueError, FileNotFoundError):
            return False
    
    def start(self) -> int:
        """Inicia shadow signals."""
        print("Iniciando APEX-Lite Shadow Signals...")
        
        if self.is_running():
            print("Shadow signals já está rodando")
            return 1
        
        # Comando para iniciar shadow signals
        cmd = [
            sys.executable, "signal_loop.py",
            "--cfg", "configs/system.yaml",
            "--outdir", "signals/outbox",
            "--interval", "300"  # 5 minutos
        ]
        
        print(f"Comando: {' '.join(cmd)}")
        
        try:
            # Iniciar processo em background
            with open(self.log_file, 'w') as log:
                process = subprocess.Popen(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    cwd=self.base_dir
                )
            
            # Salvar PID
            with open(self.pid_file, 'w') as f:
                f.write(str(process.pid))
            
            # Aguardar um pouco para verificar se iniciou corretamente
            time.sleep(2)
            
            if self.is_running():
                print(f"Shadow signals iniciado (PID: {process.pid})")
                print(f"Logs: {self.log_file}")
                print(f"Sinais: {self.signals_dir}")
                print("\n Para monitorar:")
                print(f"   tail -f {self.log_file}")
                return 0
            else:
                print("Falha ao iniciar shadow signals")
                return 1
                
        except Exception as e:
            print(f"Erro ao iniciar: {e}")
            return 1
    
    def stop(self) -> int:
        """Para shadow signals."""
        print("Parando APEX-Lite Shadow Signals...")
        
        if not self.is_running():
            print("Shadow signals não está rodando")
            # Limpar PID file se existir
            if self.pid_file.exists():
                self.pid_file.unlink()
            return 0
        
        try:
            with open(self.pid_file, 'r') as f:
                pid = int(f.read().strip())
            
            # Terminar processo
            if os.name == 'nt':  # Windows
                subprocess.run(['taskkill', '/F', '/PID', str(pid)], 
                             capture_output=True)
            else:  # Unix/Linux
                os.kill(pid, 15)  # SIGTERM
            
            # Aguardar um pouco
            time.sleep(1)
            
            # Verificar se parou
            if not self.is_running():
                print(f"Shadow signals parado (PID: {pid})")
                self.pid_file.unlink()
                return 0
            else:
                print("Processo pode ainda estar rodando")
                return 1
                
        except Exception as e:
            print(f"Erro ao parar: {e}")
            return 1
    
    def status(self) -> int:
        """Mostra status do sistema."""
        print("APEX-Lite Shadow Status")
        print("=" * 30)
        
        # Status do processo
        if self.is_running():
            with open(self.pid_file, 'r') as f:
                pid = f.read().strip()
            print(f"Shadow Signals: RODANDO (PID: {pid})")
        else:
            print("Shadow Signals: PARADO")
        
        # Contagem de sinais
        signal_files = list(self.signals_dir.glob("*.jsonl"))
        print(f"Sinais gerados: {len(signal_files)}")
        
        if signal_files:
            # Último sinal
            latest_signal = max(signal_files, key=lambda x: x.stat().st_mtime)
            mtime = time.ctime(latest_signal.stat().st_mtime)
            print(f"Último sinal: {latest_signal.name} ({mtime})")
        
        # Tamanho do log
        if self.log_file.exists():
            log_size = self.log_file.stat().st_size
            print(f"Log size: {log_size:,} bytes")
        
        # Métricas de auditoria se existirem
        metrics_file = self.artifacts_dir / "SHADOW_METRICS.json"
        if metrics_file.exists():
            try:
                with open(metrics_file, 'r') as f:
                    metrics = json.load(f)
                
                print("\n Últimas Métricas:")
                if 'global' in metrics:
                    global_metrics = metrics['global']
                    print(f"   Global: {global_metrics.get('n', 0)} sinais, "
                          f"EV: {global_metrics.get('ev', 0):.4f}, "
                          f"Win: {global_metrics.get('win', 0):.1%}")
                
                for session in ['LON', 'NY']:
                    if session in metrics:
                        sess_metrics = metrics[session]
                        print(f"   {session}: {sess_metrics.get('n', 0)} sinais, "
                              f"EV: {sess_metrics.get('ev', 0):.4f}, "
                              f"Win: {sess_metrics.get('win', 0):.1%}")
            except Exception as e:
                print(f"Erro ao ler métricas: {e}")
        
        return 0
    
    def audit(self) -> int:
        """Executa auditoria EV."""
        print("Executando auditoria EV...")
        
        cmd = [
            sys.executable, "tools/shadow_eval.py",
            "--signals-dir", "signals/outbox",
            "--h", "60",
            "--sessions", "LON,NY",
            "--out", "artifacts/SHADOW_METRICS.json"
        ]
        
        try:
            result = subprocess.run(cmd, cwd=self.base_dir, 
                                  capture_output=True, text=True)
            
            if result.returncode == 0:
                print("Auditoria EV concluída")
                
                # Mostrar métricas
                metrics_file = self.artifacts_dir / "SHADOW_METRICS.json"
                if metrics_file.exists():
                    with open(metrics_file, 'r') as f:
                        metrics = json.load(f)
                    
                    print("\nMétricas EV:")
                    print(json.dumps(metrics, indent=2))
                
                return 0
            else:
                print(f"Erro na auditoria: {result.stderr}")
                return 1
                
        except Exception as e:
            print(f"Erro ao executar auditoria: {e}")
            return 1
    
    def isolation(self) -> int:
        """Verifica isolamento do sistema."""
        print("Verificando isolamento...")
        
        # Executar script de isolamento
        script_path = self.base_dir / "tools" / "preflight_isolation.sh"
        
        if not script_path.exists():
            print(f"Script de isolamento não encontrado: {script_path}")
            return 1
        
        try:
            # No Windows, usar Git Bash ou WSL se disponível
            if os.name == 'nt':
                # Tentar Git Bash primeiro
                bash_paths = [
                    r"C:\Program Files\Git\bin\bash.exe",
                    r"C:\Program Files (x86)\Git\bin\bash.exe",
                    "bash"  # Se estiver no PATH
                ]
                
                bash_cmd = None
                for bash_path in bash_paths:
                    try:
                        subprocess.run([bash_path, "--version"], 
                                     capture_output=True, check=True)
                        bash_cmd = bash_path
                        break
                    except (subprocess.CalledProcessError, FileNotFoundError):
                        continue
                
                if bash_cmd:
                    result = subprocess.run([bash_cmd, str(script_path)], 
                                          cwd=self.base_dir, 
                                          capture_output=True, text=True)
                else:
                    print("Bash não encontrado. Executando verificação básica...")
                    # Verificação básica sem bash
                    return self._basic_isolation_check()
            else:
                result = subprocess.run(["bash", str(script_path)], 
                                      cwd=self.base_dir, 
                                      capture_output=True, text=True)
            
            print(result.stdout)
            if result.stderr:
                print(result.stderr)
            
            return result.returncode
            
        except Exception as e:
            print(f"Erro ao verificar isolamento: {e}")
            return 1

    def _basic_isolation_check(self) -> int:
        """Verificação básica de isolamento (fallback)."""
        print("Verificação básica de isolamento...")
        # Padrões suspeitos
        patterns = ['nats', 'redis', 'kafka', '/order', 'websocket.*order']
        suspicious_files = []
        # Verificar arquivos Python
        for py_file in self.base_dir.rglob("*.py"):
            if py_file.name.startswith('.'):
                continue
            try:
                with open(py_file, 'r', encoding='utf-8', errors='ignore') as f:
                    content = f.read().lower()
                for pattern in patterns:
                    if pattern in content:
                        suspicious_files.append((py_file, pattern))
            except Exception:
                continue
        if suspicious_files:
            print("FALHA: rastros suspeitos encontrados:")
            for file_path, pattern in suspicious_files:
                print(f"   {file_path}: {pattern}")
            return 1
        else:
            print("OK: isolamento garantido")
            return 0

def main():
    parser = argparse.ArgumentParser(description="APEX-Lite Shadow Control")
    parser.add_argument('action', choices=['start', 'stop', 'status', 'audit', 'isolation'],
                       help='Ação a executar')
    
    args = parser.parse_args()
    
    control = ShadowControl()
    
    if args.action == 'start':
        return control.start()
    elif args.action == 'stop':
        return control.stop()
    elif args.action == 'status':
        return control.status()
    elif args.action == 'audit':
        return control.audit()
    elif args.action == 'isolation':
        return control.isolation()

if __name__ == "__main__":
    sys.exit(main())