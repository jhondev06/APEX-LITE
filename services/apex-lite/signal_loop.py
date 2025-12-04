#!/usr/bin/env python3
"""
APEX-Lite: Sistema de Sinais Isolado

Sistema isolado de geração de sinais que escreve apenas em arquivos
(outbox) com Telegram opcional. Sem integração com bus ou execução automática.

Mantra: APEX-Lite decide (CRYPTO, isolado). Sem entrelaçar nada.

Usage:
    python signal_loop.py --cfg configs/system.yaml \
        --outdir signals/outbox --interval 5
"""

import argparse
import sys
import os
import time
import json
from pathlib import Path
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
import yaml
import joblib
import requests
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

# Add parent directories to path
sys.path.append(str(Path(__file__).parent.parent))
sys.path.append(str(Path(__file__).parent.parent / 'apex_lite'))

try:
    from apex_lite.data_unification import load_and_unify_data
except ImportError:
    # Fallback: usar dados mock para demonstração
    def load_and_unify_data(data_dir, symbols, filter_hold=True):
        import pandas as pd
        import numpy as np
        # Criar dados mock para demonstração
        n_samples = 100
        n_features = 30
        X = pd.DataFrame(
            np.random.randn(n_samples, n_features),
            columns=[f'feature_{i}' for i in range(n_features)]
        )
        y = pd.Series(np.random.choice([0, 1], n_samples))
        return X, y

class APEXSignalGenerator:
    """Gerador de sinais isolado do APEX-Lite."""
    
    def __init__(self, config: dict, output_dir: str):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Configurações de thresholds
        self.thresholds = config.get('thresholds', {})
        self.tau_auto = self.thresholds.get('tau_auto', 0.68)
        self.tau_prop = self.thresholds.get('tau_prop', 0.72)
        
        # Configurações de calibração
        self.calibration = config.get('calibration', {})
        self.isotonic_path = self.calibration.get('isotonic_path')
        
        # Configurações de output
        self.outputs = config.get('outputs', {})
        self.telegram_config = self.outputs.get('telegram', {})
        self.telegram_enabled = self.telegram_config.get('enabled', False)
        
        # Estado interno
        self.models = {}
        self.calibrator = None
        self.last_signal_time = None
        self.signal_history = []
        
        print(f"Signal Generator configurado:")
        print(f"   Output dir: {self.output_dir}")
        print(f"   Thresholds: tau_auto={self.tau_auto:.3f}, tau_prop={self.tau_prop:.3f}")
        print(f"   Telegram: {'Habilitado' if self.telegram_enabled else 'Desabilitado'}")
    
    def load_models(self, artifacts_dir: str = 'artifacts'):
        """Carrega modelos treinados."""
        print("\nCarregando modelos...")
        
        # Modelos especialistas
        model_files = {
            'breakout_expert': 'breakout_expert.joblib',
            'trend_expert': 'trend_expert.joblib',
            'gating_system': 'gating_system.joblib'
        }
        
        for model_name, filename in model_files.items():
            model_path = os.path.join(artifacts_dir, filename)
            if os.path.exists(model_path):
                self.models[model_name] = joblib.load(model_path)
                print(f"OK {model_name} carregado")
            else:
                raise FileNotFoundError(f"Modelo não encontrado: {model_path}")
        
        # Calibrador isotônico (opcional)
        if self.isotonic_path and os.path.exists(self.isotonic_path):
            self.calibrator = joblib.load(self.isotonic_path)
            print(f"OK Calibrador isotonico carregado: {self.isotonic_path}")
        else:
            print(f"AVISO: Calibrador nao encontrado, usando probabilidades raw")
    
    def get_latest_data(self, symbols: List[str] = None) -> pd.DataFrame:
        """Obtém dados mais recentes para geração de sinais."""
        if symbols is None:
            symbols = ['BTCUSDT', 'ETHUSDT']
        
        # Em produção, isso seria uma conexão real com exchange
        # Por agora, usar dados processados mais recentes
        try:
            X, _ = load_and_unify_data(
                data_dir='../../data/processed',
                symbols=symbols,
                filter_hold=True
            )
            
            # Pegar últimas N observações para contexto
            latest_data = X.tail(100)  # Últimas 100 observações
            
            return latest_data
            
        except Exception as e:
            print(f"ERRO ao carregar dados: {e}")
            return pd.DataFrame()
    
    def generate_signal(self, data: pd.DataFrame) -> Dict:
        """Gera sinal de trading baseado nos dados atuais."""
        
        if len(data) == 0:
            return {'error': 'Dados insuficientes'}
        
        # Usar última observação para predição
        X_current = data.tail(1)
        
        # Predições dos especialistas
        breakout_proba = self.models['breakout_expert'].predict_proba(X_current)[0, 1]
        trend_proba = self.models['trend_expert'].predict_proba(X_current)[0, 1]
        
        # Features para gating
        gating_features = pd.DataFrame({
            'breakout_proba': [breakout_proba],
            'trend_proba': [trend_proba]
        })
        
        # Adicionar features de contexto
        context_features = ['volatility_regime', 'market_regime']
        for feat in context_features:
            if feat in X_current.columns:
                gating_features[feat] = X_current[feat].values
            else:
                gating_features[feat] = [0.5]  # Valor neutro
        
        # Predição do ensemble
        ensemble_proba = self.models['gating_system'].predict_proba(gating_features)[0, 1]
        
        # Aplicar calibração se disponível
        if self.calibrator is not None:
            ensemble_proba_calibrated = self.calibrator.predict([ensemble_proba])[0]
        else:
            ensemble_proba_calibrated = ensemble_proba
        
        # Determinar sinal
        signal = self.determine_signal(ensemble_proba_calibrated)
        
        # Calcular confiança
        confidence = self.calculate_confidence(ensemble_proba_calibrated)
        
        # Criar objeto de sinal
        signal_obj = {
            'timestamp': datetime.now().isoformat(),
            'signal': signal,
            'confidence': confidence,
            'probabilities': {
                'breakout': float(breakout_proba),
                'trend': float(trend_proba),
                'ensemble_raw': float(ensemble_proba),
                'ensemble_calibrated': float(ensemble_proba_calibrated)
            },
            'thresholds': {
                'tau_auto': self.tau_auto,
                'tau_prop': self.tau_prop
            },
            'metadata': {
                'model_version': '1.0.0',
                'calibrated': self.calibrator is not None,
                'data_points': len(data)
            }
        }
        
        return signal_obj
    
    def determine_signal(self, probability: float) -> str:
        """Determina sinal baseado na probabilidade e thresholds."""
        
        if probability >= self.tau_auto:
            return 'BUY'
        elif probability <= (1 - self.tau_auto):
            return 'SELL'
        else:
            return 'HOLD'
    
    def calculate_confidence(self, probability: float) -> str:
        """Calcula nível de confiança do sinal."""
        
        # Distância do threshold
        if probability >= self.tau_prop:
            return 'HIGH'
        elif probability >= self.tau_auto or probability <= (1 - self.tau_auto):
            return 'MEDIUM'
        else:
            return 'LOW'
    
    def should_emit_signal(self, signal_obj: Dict) -> bool:
        """Determina se deve emitir o sinal (filtros de qualidade)."""
        
        # Filtro 1: Apenas sinais de confiança média ou alta
        if signal_obj['confidence'] == 'LOW':
            return False
        
        # Filtro 2: Apenas BUY/SELL (não HOLD)
        if signal_obj['signal'] == 'HOLD':
            return False
        
        # Filtro 3: Cooldown entre sinais (evitar spam)
        if self.last_signal_time:
            time_since_last = datetime.now() - self.last_signal_time
            if time_since_last < timedelta(minutes=5):  # Mínimo 5 minutos
                return False
        
        # Filtro 4: Evitar sinais repetidos
        if self.signal_history:
            last_signal = self.signal_history[-1]
            if (last_signal['signal'] == signal_obj['signal'] and 
                last_signal['confidence'] == signal_obj['confidence']):
                return False
        
        return True
    
    def save_signal_to_outbox(self, signal_obj: Dict):
        """Salva sinal no diretório outbox."""
        
        # Aplicar patch: writer isolado em JSONL conforme especificado
        from pathlib import Path
        outdir = Path(self.output_dir).expanduser()
        outdir.mkdir(parents=True, exist_ok=True)
        
        # Formato do nome: {timestamp}_{symbol}_{side}.jsonl
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        symbol = signal_obj.get('symbol', 'MULTI')  # Default para multi-symbol
        side = signal_obj['signal']
        fn = f"{ts}_{symbol}_{side}.jsonl"
        
        filepath = outdir / fn
        filepath.write_text(json.dumps(signal_obj, ensure_ascii=False)+"\n", encoding="utf-8")
        
        print(f"Sinal salvo: {filepath}")
    
    def send_telegram_notification(self, signal_obj: Dict):
        """Envia notificação via Telegram (opcional) com resiliência."""
        
        # Telegram opcional (isolado; com retry leve)
        if not self.outputs.get("telegram", {}).get("enabled"):
            return
        
        import requests, os, time
        tok = os.getenv("TELEGRAM_BOT_TOKEN")
        chat = os.getenv("TELEGRAM_CHAT_ID")
        
        if not tok or not chat:
            print("AVISO: Telegram habilitado mas TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID ausentes")
            return
        
        # Template personalizado
        tpl = self.outputs["telegram"].get("template", "APEX-Lite | {symbol} | {side} | p={p:.3f} | τ=0.510 | ts={ts}")
        
        # Preparar dados para template
        sig_data = {
            "symbol": signal_obj.get("symbol", "MULTI"),
            "side": signal_obj["signal"],
            "p": signal_obj["probabilities"]["ensemble_calibrated"],
            "ts": datetime.now().strftime("%H:%M:%S")
        }
        
        # Aplicar template
        msg = tpl.format(**sig_data)
        
        # Retry com resiliência
        for attempt in range(2):
            try:
                r = requests.post(
                    f"https://api.telegram.org/bot{tok}/sendMessage",
                    json={"chat_id": chat, "text": msg[:4096]},
                    timeout=5
                )
                
                if r.ok:
                    print(f"Telegram sent 200: {signal_obj['signal']}")
                    break
                    
                if r.status_code == 429:  # Rate limit
                    time.sleep(1.2)
                else:
                    print(f"ERRO Telegram {r.status_code}: {r.text[:100]}")
                    
            except Exception as e:
                print(f"ERRO Telegram excecao (tentativa {attempt+1}): {e}")
                time.sleep(0.8)
    
    def run_signal_loop(self, interval_minutes: int = 5):
        """Executa loop principal de geração de sinais."""
        
        print(f"\nIniciando Signal Loop (intervalo: {interval_minutes}min)")
        print("=" * 50)
        print("MODO ISOLADO: Sinais apenas em arquivos")
        print("SEM EXECUCAO AUTOMATICA")
        print("=" * 50)
        
        iteration = 0
        
        try:
            while True:
                iteration += 1
                loop_start = datetime.now()
                
                print(f"\nIteracao {iteration} - {loop_start.strftime('%Y-%m-%d %H:%M:%S')}")
                
                try:
                    # Obter dados mais recentes
                    data = self.get_latest_data()
                    
                    if len(data) == 0:
                        print("AVISO: Dados insuficientes, pulando iteracao")
                    else:
                        # Gerar sinal
                        signal_obj = self.generate_signal(data)
                        
                        if 'error' in signal_obj:
                            print(f"ERRO na geracao: {signal_obj['error']}")
                        else:
                            signal = signal_obj['signal']
                            confidence = signal_obj['confidence']
                            prob = signal_obj['probabilities']['ensemble_calibrated']
                            
                            print(f"Sinal: {signal} | Confianca: {confidence} | Prob: {prob:.3f}")
                            
                            # Verificar se deve emitir
                            if self.should_emit_signal(signal_obj):
                                print(f"OK Emitindo sinal: {signal} ({confidence})")
                                
                                # Salvar em outbox
                                self.save_signal_to_outbox(signal_obj)
                                
                                # Enviar Telegram se habilitado
                                self.send_telegram_notification(signal_obj)
                                
                                # Atualizar estado
                                self.last_signal_time = datetime.now()
                                self.signal_history.append(signal_obj)
                                
                                # Manter apenas últimos 10 sinais no histórico
                                if len(self.signal_history) > 10:
                                    self.signal_history.pop(0)
                            else:
                                print(f"Sinal filtrado: {signal} ({confidence})")
                
                except Exception as e:
                    print(f"ERRO na iteracao {iteration}: {e}")
                
                # Calcular tempo de sleep
                loop_duration = (datetime.now() - loop_start).total_seconds()
                sleep_time = max(0, (interval_minutes * 60) - loop_duration)
                
                if sleep_time > 0:
                    print(f"Aguardando {sleep_time:.1f}s ate proxima iteracao...")
                    time.sleep(sleep_time)
                
        except KeyboardInterrupt:
            print("\nSignal Loop interrompido pelo usuario")
        except Exception as e:
            print(f"\nERRO fatal no Signal Loop: {e}")
            sys.exit(1)
        
        print("\nSignal Loop finalizado")
    
    def cleanup_old_signals(self, max_age_hours: int = 24):
        """Remove sinais antigos do outbox."""
        
        cutoff_time = datetime.now() - timedelta(hours=max_age_hours)
        removed_count = 0
        
        for signal_file in self.output_dir.glob('signal_*.jsonl'):
            try:
                # Extrair timestamp do nome do arquivo
                timestamp_str = signal_file.stem.split('_', 1)[1]
                file_time = datetime.strptime(timestamp_str, '%Y%m%d_%H%M%S')
                
                if file_time < cutoff_time:
                    signal_file.unlink()
                    removed_count += 1
                    
            except Exception as e:
                print(f"ERRO ao processar {signal_file}: {e}")
        
        if removed_count > 0:
            print(f"Removidos {removed_count} sinais antigos")

def load_config(config_path: str) -> dict:
    """Carrega configuração do sistema."""
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def main():
    parser = argparse.ArgumentParser(description='APEX-Lite Signal Loop')
    parser.add_argument('--cfg', required=True, help='Arquivo de configuração')
    parser.add_argument('--outdir', required=True, help='Diretório de saída dos sinais')
    parser.add_argument('--interval', type=int, default=5, help='Intervalo em minutos')
    parser.add_argument('--artifacts-dir', default='artifacts', help='Diretório dos artefatos')
    parser.add_argument('--cleanup', action='store_true', help='Limpar sinais antigos')
    
    args = parser.parse_args()
    
    print("APEX-Lite: Sistema de Sinais Isolado")
    print("=" * 40)
    print("IMPORTANTE: Sistema isolado, sem execucao automatica")
    print("Sinais salvos apenas em arquivos para analise manual")
    print("=" * 40)
    
    # Carregar configuração
    config = load_config(args.cfg)
    print(f"OK Configuracao carregada: {args.cfg}")
    
    # Criar gerador de sinais
    signal_generator = APEXSignalGenerator(config, args.outdir)
    
    # Carregar modelos
    signal_generator.load_models(args.artifacts_dir)
    
    # Limpeza se solicitada
    if args.cleanup:
        signal_generator.cleanup_old_signals()
    
    # Executar loop de sinais
    signal_generator.run_signal_loop(args.interval)

if __name__ == '__main__':
    main()