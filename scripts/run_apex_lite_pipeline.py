#!/usr/bin/env python3
"""
APEX-Lite Complete Pipeline Script
Executa todo o pipeline APEX-Lite: ingestão -> features -> treinamento -> backtest
"""

import sys
import subprocess
from pathlib import Path
from datetime import datetime
import time

# Add apex_lite to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from apex_lite.utils.logger import setup_logger


def run_script(script_name: str, description: str) -> bool:
    """Run a Python script and return success status
    
    Args:
        script_name: Name of the script to run
        description: Description for logging
    
    Returns:
        True if successful
    """
    logger = setup_logger(__name__)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"INICIANDO: {description}")
    logger.info(f"Script: {script_name}")
    logger.info(f"Horário: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Run the script
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=True,
            text=True,
            cwd=Path(__file__).parent
        )
        
        end_time = time.time()
        duration = end_time - start_time
        
        if result.returncode == 0:
            logger.info(f"\n SUCESSO: {description}")
            logger.info(f"Duração: {duration:.1f} segundos")
            
            # Log last few lines of output
            if result.stdout:
                output_lines = result.stdout.strip().split('\n')
                logger.info("Últimas linhas de saída:")
                for line in output_lines[-5:]:
                    if line.strip():
                        logger.info(f"   {line}")
            
            return True
        else:
            logger.error(f"\n FALHA: {description}")
            logger.error(f"Duração: {duration:.1f} segundos")
            logger.error(f"Código de saída: {result.returncode}")
            
            # Log error output
            if result.stderr:
                logger.error("Erro:")
                for line in result.stderr.strip().split('\n'):
                    if line.strip():
                        logger.error(f"   {line}")
            
            # Log stdout for debugging
            if result.stdout:
                logger.error("Saída padrão:")
                for line in result.stdout.strip().split('\n')[-10:]:
                    if line.strip():
                        logger.error(f"   {line}")
            
            return False
            
    except Exception as e:
        end_time = time.time()
        duration = end_time - start_time
        
        logger.error(f"\nExceção: {description}")
        logger.error(f"Duração: {duration:.1f} segundos")
        logger.error(f"Erro: {e}")
        
        import traceback
        traceback.print_exc()
        
        return False


def check_prerequisites() -> bool:
    """Check if all required files exist
    
    Returns:
        True if all prerequisites are met
    """
    logger = setup_logger(__name__)
    logger.info("Verificando pré-requisitos...")
    
    required_files = [
        'config.yaml',
        'start_data_ingestion.py',
        'process_features_labels.py',
        'train_models.py',
        'run_backtest.py'
    ]
    
    missing_files = []
    
    for file_name in required_files:
        file_path = Path(file_name)
        if not file_path.exists():
            missing_files.append(file_name)
        else:
            logger.info(f"OK: {file_name}")
    
    if missing_files:
        logger.error(f"Arquivos faltando: {missing_files}")
        return False
    
    logger.info("Todos os pré-requisitos atendidos")
    return True


def main():
    """Main pipeline function"""
    logger = setup_logger(__name__)
    
    pipeline_start_time = time.time()
    
    logger.info("\n" + "="*80)
    logger.info("APEX-LITE COMPLETE PIPELINE")
    logger.info("Sistema de Trading com ML e Gating")
    logger.info(f"Início: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("="*80)
    
    # Check prerequisites
    if not check_prerequisites():
        logger.error("Pré-requisitos não atendidos. Pipeline abortado.")
        return False
    
    # Define pipeline steps
    pipeline_steps = [
        {
            'script': 'start_data_ingestion.py',
            'description': 'Ingestão de Dados do Binance Vision',
            'required': True
        },
        {
            'script': 'process_features_labels.py',
            'description': 'Processamento de Features e Labels Triple-Barrier',
            'required': True
        },
        {
            'script': 'train_models.py',
            'description': 'Treinamento de Modelos Breakout e Trend',
            'required': True
        },
        {
            'script': 'run_backtest.py',
            'description': 'Execução de Backtest com Sistema de Gating',
            'required': True
        }
    ]
    
    # Execute pipeline steps
    successful_steps = 0
    total_steps = len(pipeline_steps)
    
    for i, step in enumerate(pipeline_steps, 1):
        logger.info(f"\nETAPA {i}/{total_steps}: {step['description']}")
        
        success = run_script(step['script'], step['description'])
        
        if success:
            successful_steps += 1
            logger.info(f"Etapa {i} concluída com sucesso")
        else:
            logger.error(f"Etapa {i} falhou")
            if step['required']:
                logger.error(f"Etapa obrigatória falhou. Pipeline interrompido.")
                break
            else:
                logger.warning(f"Etapa opcional falhou. Continuando...")
    
    # Pipeline summary
    pipeline_end_time = time.time()
    total_duration = pipeline_end_time - pipeline_start_time
    
    logger.info("\n" + "="*80)
    logger.info("RESUMO DO PIPELINE APEX-LITE")
    logger.info(f"Duração total: {total_duration/60:.1f} minutos")
    logger.info(f"Etapas concluídas: {successful_steps}/{total_steps}")
    
    if successful_steps == total_steps:
        logger.info("\n PIPELINE CONCLUÍDO COM SUCESSO!")
        logger.info("\n Resultados disponíveis em:")
        logger.info("   Dados: apex_lite/data/processed/")
        logger.info("   Modelos: apex_lite/artifacts/")
        logger.info("   Backtest: apex_lite/artifacts/backtest_results/")
        logger.info("\nPróximos passos sugeridos:")
        logger.info("1. Analisar resultados do backtest")
        logger.info("2. Ajustar parâmetros se necessário")
        logger.info("3. Implementar trading ao vivo (com cuidado!)")
        logger.info("4. Monitorar performance em tempo real")
        
        return True
    else:
        logger.error("\n PIPELINE FALHOU")
        logger.error(f"{total_steps - successful_steps} etapa(s) falharam")
        logger.info("\nSugestões para resolução:")
        logger.info("1. Verificar logs de erro acima")
        logger.info("2. Verificar configuração em config.yaml")
        logger.info("3. Verificar dependências instaladas")
        logger.info("4. Verificar espaço em disco disponível")
        logger.info("5. Verificar conexão com internet")
        
        return False


if __name__ == "__main__":
    success = main()
    
    if success:
        print("\n" + "="*50)
        print("APEX-LITE PIPELINE CONCLUÍDO!")
        print("Sistema pronto para uso")
        print("="*50)
    else:
        print("\n" + "="*50)
        print("PIPELINE FALHOU")
        print("PIPELINE FALHOU")
        print("="*50)
    
    sys.exit(0 if success else 1)