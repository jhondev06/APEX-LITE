#!/usr/bin/env python3
"""
APEX-Lite: Resumo de Backtest

Gera relatório rápido e legível dos resultados do backtest.

Usage:
    python tools/summarize_bt.py --in artifacts/bt_metrics.json --out artifacts/BT_SUMMARY.md
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

def load_backtest_metrics(file_path: str) -> dict:
    """Carrega métricas do backtest."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")
    
    with open(file_path, 'r') as f:
        metrics = json.load(f)
    
    print(f"Métricas carregadas: {file_path}")
    return metrics

def format_percentage(value: float) -> str:
    """Formata valor como percentual."""
    return f"{value:.1%}"

def format_currency(value: float) -> str:
    """Formata valor como moeda."""
    return f"${value:,.2f}"

def format_number(value: float, decimals: int = 2) -> str:
    """Formata número com decimais."""
    return f"{value:.{decimals}f}"

def get_go_nogo_status(metrics: dict) -> tuple:
    """Determina status GO/NO-GO baseado nas métricas."""
    
    # Critérios GO/NO-GO - mapear chaves corretas
    criteria = {
        'profit_factor': metrics.get('pf', 0) >= 1.4,
        'sharpe_ratio': metrics.get('sharpe', 0) >= 1.5,
        'max_drawdown': (metrics.get('dd_pct', 100) / 100) <= 0.08,  # 8%
        'win_rate': metrics.get('win_rate', 0) >= 0.52,  # 52%
        'total_trades': metrics.get('trades', 0) >= 200  # 200 trades
    }
    
    all_pass = all(criteria.values())
    
    return all_pass, criteria

def generate_summary_markdown(metrics: dict) -> str:
    """Gera relatório em Markdown."""
    
    go_status, criteria = get_go_nogo_status(metrics)
    
    # Header
    summary = f"""# APEX-Lite Backtest Summary

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Decisão
**Status:** {'GO' if go_status else 'NO-GO'}
| Critério | Valor | Threshold | Status |
|----------|-------|-----------|--------|
| Profit Factor | {format_number(metrics.get('pf', 0))} | ≥ 1.4 | {'OK' if criteria['profit_factor'] else 'NOK'} |
| Sharpe Ratio | {format_number(metrics.get('sharpe', 0))} | ≥ 1.5 | {'OK' if criteria['sharpe_ratio'] else 'NOK'} |
| Max Drawdown | {format_percentage(metrics.get('dd_pct', 0) / 100)} | ≤ 8% | {'OK' if criteria['max_drawdown'] else 'NOK'} |
| Win Rate | {format_percentage(metrics.get('win_rate', 0))} | ≥ 52% | {'OK' if criteria['win_rate'] else 'NOK'} |
| Total Trades | {metrics.get('trades', 0):,} | ≥ 200 | {'OK' if criteria['total_trades'] else 'NOK'} |

## Performance Overview

### Returns
- **Initial Capital:** {format_currency(metrics.get('initial_capital', 0))}
- **Final Value:** {format_currency(metrics.get('final_value', 0))}
- **Total Return:** {format_percentage(metrics.get('total_return', 0))}
- **Total P&L:** {format_currency(metrics.get('total_pnl', 0))}

### Risk Metrics
- **Max Drawdown:** {format_percentage(metrics.get('max_drawdown', 0))}
- **Sharpe Ratio:** {format_number(metrics.get('sharpe_ratio', 0))}
- **Volatility:** {format_percentage(metrics.get('volatility', 0)) if 'volatility' in metrics else 'N/A'}

### Trading Statistics
- **Total Trades:** {metrics.get('total_trades', 0):,}
- **Winning Trades:** {metrics.get('winning_trades', 0):,}
- **Losing Trades:** {metrics.get('losing_trades', 0):,}
- **Win Rate:** {format_percentage(metrics.get('win_rate', 0))}
- **Profit Factor:** {format_number(metrics.get('profit_factor', 0))}

### P&L Breakdown
- **Gross Profit:** {format_currency(metrics.get('gross_profit', 0))}
- **Gross Loss:** {format_currency(metrics.get('gross_loss', 0))}
- **Average Win:** {format_currency(metrics.get('avg_win', 0))}
- **Average Loss:** {format_currency(metrics.get('avg_loss', 0))}
- **Transaction Costs:** {format_currency(metrics.get('total_transaction_costs', 0))}

### Timing
- **Average Trade Duration:** {format_number(metrics.get('avg_duration_minutes', 0) / 60, 1)} hours
"""
    
    # Adicionar seção de trades se disponível
    if 'trades_data' in metrics and metrics['trades_data']:
        trades = metrics['trades_data']
        
        # Análise por exit reason
        exit_reasons = {}
        for trade in trades:
            reason = trade.get('exit_reason', 'unknown')
            exit_reasons[reason] = exit_reasons.get(reason, 0) + 1
        
        summary += "\n## Análise de Trades\n\n### Exit Reasons\n\n"
        for reason, count in sorted(exit_reasons.items(), key=lambda x: x[1], reverse=True):
            percentage = count / len(trades) * 100
            summary += f"- **{reason.replace('_', ' ').title()}:** {count} trades ({percentage:.1f}%)\n"
        
        # Top 5 melhores e piores trades
        sorted_trades = sorted(trades, key=lambda x: x.get('net_pnl', 0), reverse=True)
        
        summary += "\n### Top 5 Best Trades\n\n"
        for i, trade in enumerate(sorted_trades[:5], 1):
            pnl = trade.get('net_pnl', 0)
            duration = trade.get('duration_minutes', 0) / 60
            summary += f"{i}. **{format_currency(pnl)}** - {trade.get('side', 'N/A')} {trade.get('symbol', 'N/A')} ({duration:.1f}h)\n"
        
        summary += "\n### Top 5 Worst Trades\n\n"
        for i, trade in enumerate(sorted_trades[-5:], 1):
            pnl = trade.get('net_pnl', 0)
            duration = trade.get('duration_minutes', 0) / 60
            summary += f"{i}. **{format_currency(pnl)}** - {trade.get('side', 'N/A')} {trade.get('symbol', 'N/A')} ({duration:.1f}h)\n"
    
    # Adicionar recomendações
    summary += "\n## Recomendações\n\n"
    
    if go_status:
        summary += "**Todos os critérios atendidos para avanço.**\n- Considerar iniciar com tamanhos de posição reduzidos\n- Monitorar performance cuidadosamente nas primeiras 48 horas\n- Habilitar notificações de sinal conforme necessidade\n"
    else:
        summary += "**Critérios não atendidos:**\n"
        
        if not criteria['profit_factor']:
            summary += f"- Profit Factor too low ({format_number(metrics.get('profit_factor', 0))} < 1.4)\n"
        if not criteria['sharpe_ratio']:
            summary += f"- Sharpe Ratio too low ({format_number(metrics.get('sharpe_ratio', 0))} < 1.5)\n"
        if not criteria['max_drawdown']:
            summary += f"- Max Drawdown too high ({format_percentage(metrics.get('max_drawdown', 0))} > 8%)\n"
        if not criteria['win_rate']:
            summary += f"- Win Rate too low ({format_percentage(metrics.get('win_rate', 0))} < 52%)\n"
        if not criteria['total_trades']:
            summary += f"- Insufficient trades ({metrics.get('total_trades', 0)} < 200)\n"
        
        summary += "\n**Recommended actions:**\n"
        summary += "- Review and optimize model parameters\n"
        summary += "- Adjust risk management settings\n"
        summary += "- Consider longer backtest period\n"
        summary += "- Re-evaluate feature engineering\n"
    
    # Footer
    summary += f"\n---\n\n*Generated by APEX-Lite Backtest Summarizer*\n"
    summary += f"*Mantra: APEX-Lite decide (CRYPTO, isolado). Sem entrelaçar nada.*\n"
    
    return summary

def main():
    parser = argparse.ArgumentParser(description='Gerar resumo de backtest')
    parser.add_argument('--in', dest='input_file', required=True, 
                       help='Arquivo JSON com métricas do backtest')
    parser.add_argument('--out', required=True, help='Arquivo Markdown de saída')
    
    args = parser.parse_args()
    
    print("APEX-Lite: Resumo de Backtest")
    print("=" * 35)
    
    # Carregar métricas
    metrics = load_backtest_metrics(args.input_file)
    
    # Gerar resumo
    summary_md = generate_summary_markdown(metrics)
    
    # Salvar arquivo
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w', encoding='utf-8') as f:
        f.write(summary_md)
    
    print(f"Resumo salvo: {args.out}")
    
    # Mostrar status GO/NO-GO
    go_status, _ = get_go_nogo_status(metrics)
    print(f"\n**Status:** {'GO' if go_status else 'NO-GO'}")
    
    # Métricas principais
    print("\nMétricas Principais:")
    print(f"   Retorno: {format_percentage(metrics.get('total_return', 0))}")
    print(f"   Profit Factor: {format_number(metrics.get('pf', 0))}")
    print(f"   Sharpe: {format_number(metrics.get('sharpe', 0))}")
    print(f"   Max DD: {format_percentage(metrics.get('dd_pct', 0) / 100)}")
    print(f"   Win Rate: {format_percentage(metrics.get('win_rate', 0))}")
    print(f"   Trades: {metrics.get('trades', 0):,}")
    
    print("Resumo de backtest gerado com sucesso!")

if __name__ == '__main__':
    main()