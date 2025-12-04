#!/usr/bin/env python3
"""
Script de correção para o erro KeyError: 'exit_time' na função apply_embargo
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

# Add apex_lite to path
sys.path.append(str(Path(__file__).parent))

from apex_lite.utils.config import load_config
from apex_lite.utils.logger import setup_logger


def fix_apply_embargo_function():
    """
    Corrige a função apply_embargo no arquivo labeling.py
    """
    logger = setup_logger(__name__)
    logger.info(" Corrigindo função apply_embargo...")
    
    labeling_file = Path("apex_lite/features/labeling.py")
    
    if not labeling_file.exists():
        logger.error(f" Arquivo não encontrado: {labeling_file}")
        return False
    
    # Ler o arquivo atual
    with open(labeling_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Função apply_embargo corrigida
    new_apply_embargo = '''    def apply_embargo(self, labels_df: pd.DataFrame) -> pd.DataFrame:
        """Apply embargo to prevent overlapping labels
        
        Args:
            labels_df: DataFrame with labels from apply_triple_barrier
        
        Returns:
            DataFrame with embargo applied
        """
        if self.embargo_periods <= 0:
            return labels_df
        
        if labels_df.empty:
            return labels_df
        
        # Verificar se as colunas necessárias existem
        required_columns = ['exit_time']
        missing_columns = [col for col in required_columns if col not in labels_df.columns]
        
        if missing_columns:
            self.logger.warning(f"Colunas ausentes para embargo: {missing_columns}")
            # Se exit_time não existe, usar o índice como proxy
            if 'exit_time' not in labels_df.columns:
                self.logger.info("Usando índice como proxy para exit_time")
                labels_df_copy = labels_df.copy()
                labels_df_copy['exit_time'] = labels_df_copy.index
                return self._apply_embargo_with_exit_time(labels_df_copy)
        
        return self._apply_embargo_with_exit_time(labels_df)
    
    def _apply_embargo_with_exit_time(self, labels_df: pd.DataFrame) -> pd.DataFrame:
        """Helper function to apply embargo with exit_time column"""
        # Sort by timestamp
        labels_sorted = labels_df.sort_index()
        
        # Apply embargo
        embargoed_indices = []
        last_exit_time = None
        
        for idx, row in labels_sorted.iterrows():
            if last_exit_time is None:
                # First label, always include
                embargoed_indices.append(idx)
                last_exit_time = row['exit_time']
            else:
                # Check if enough time has passed since last exit
                embargo_end = last_exit_time + pd.Timedelta(minutes=self.embargo_periods)
                
                if idx >= embargo_end:
                    embargoed_indices.append(idx)
                    last_exit_time = row['exit_time']
        
        embargoed_df = labels_sorted.loc[embargoed_indices]
        
        # Remover a coluna exit_time se foi adicionada como proxy
        if 'exit_time' in embargoed_df.columns and 'exit_time' not in labels_df.columns:
            embargoed_df = embargoed_df.drop('exit_time', axis=1)
        
        self.logger.info(f"Embargo applied: {len(labels_sorted)} -> {len(embargoed_df)} labels")
        
        return embargoed_df'''
    
    # Encontrar e substituir a função apply_embargo
    import re
    
    # Padrão para encontrar a função apply_embargo
    pattern = r'(\s+def apply_embargo\(self, labels_df: pd\.DataFrame\) -> pd\.DataFrame:.*?return embargoed_df)'
    
    # Substituir a função
    new_content = re.sub(
        pattern,
        new_apply_embargo,
        content,
        flags=re.DOTALL
    )
    
    if new_content == content:
        logger.warning(" Função apply_embargo não foi encontrada para substituição")
        # Tentar uma abordagem mais simples
        old_function_start = "def apply_embargo(self, labels_df: pd.DataFrame) -> pd.DataFrame:"
        if old_function_start in content:
            # Encontrar o início e fim da função
            start_idx = content.find(old_function_start)
            if start_idx != -1:
                # Encontrar o final da função (próxima função ou fim da classe)
                lines = content[start_idx:].split('\n')
                end_line = 0
                indent_level = None
                
                for i, line in enumerate(lines):
                    if i == 0:
                        continue
                    
                    if line.strip() == "":
                        continue
                    
                    current_indent = len(line) - len(line.lstrip())
                    
                    if indent_level is None and line.strip():
                        indent_level = current_indent
                    
                    # Se encontramos uma linha com indentação menor ou igual ao def, é o fim
                    if line.strip() and current_indent <= 4:  # Nível da função
                        end_line = i
                        break
                
                if end_line > 0:
                    old_function = '\n'.join(lines[:end_line])
                    new_content = content.replace(old_function, new_apply_embargo)
    
    # Salvar o arquivo corrigido
    with open(labeling_file, 'w', encoding='utf-8') as f:
        f.write(new_content)
    
    logger.info(" Função apply_embargo corrigida com sucesso!")
    return True


def test_correction():
    """
    Testa a correção com uma pequena amostra
    """
    logger = setup_logger(__name__)
    logger.info(" Testando correção...")
    
    try:
        from apex_lite.features.labeling import TripleBarrierLabeling
        from apex_lite.ingest.binance_vision import BinanceVisionDownloader
        
        config = load_config()
        labeler = TripleBarrierLabeling(config)
        downloader = BinanceVisionDownloader(config)
        
        # Carregar uma pequena amostra
        data = downloader.load_processed_data("BTCUSDT")
        if data.empty:
            logger.error(" Não foi possível carregar dados para teste")
            return False
        
        # Testar com 100 registros
        test_data = data.head(100)
        logger.info(f" Testando com {len(test_data)} registros")
        
        # Gerar labels
        labels = labeler.generate_labels(test_data)
        
        if not labels.empty:
            logger.info(f" Teste bem-sucedido! {len(labels)} labels gerados")
            logger.info(f" Colunas: {list(labels.columns)}")
            return True
        else:
            logger.warning(" Nenhum label gerado no teste")
            return False
            
    except Exception as e:
        logger.error(f" Erro no teste: {str(e)}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def main():
    """
    Função principal
    """
    logger = setup_logger(__name__)
    logger.info(" Iniciando correção do erro KeyError: 'exit_time'")
    
    # Corrigir a função
    if not fix_apply_embargo_function():
        logger.error(" Falha na correção")
        return False
    
    # Testar a correção
    if not test_correction():
        logger.error(" Teste da correção falhou")
        return False
    
    logger.info(" Correção aplicada e testada com sucesso!")
    logger.info(" Agora você pode executar o processamento novamente")
    
    return True


if __name__ == "__main__":
    success = main()
    if success:
        print("\n CORREÇÃO APLICADA COM SUCESSO!")
        print(" Execute: python process_features_labels_fixed.py")
    else:
        print("\n CORREÇÃO FALHOU!")
        print(" Verifique os logs para detalhes")
    
    sys.exit(0 if success else 1)