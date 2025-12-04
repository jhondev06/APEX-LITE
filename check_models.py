import joblib
import os

models = ['breakout_expert.joblib', 'trend_expert.joblib', 'gating_system.joblib']
print('Verificando modelos:')

for model_name in models:
    model_path = f'artifacts/{model_name}'
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            print(f'{model_name}: {type(model)} - OK')
            # Verificar se tem predict_proba
            if hasattr(model, 'predict_proba'):
                print(f'  - predict_proba: Disponível')
            else:
                print(f'  - predict_proba: ERRO - Não disponível!')
        except Exception as e:
            print(f'{model_name}: ERRO - {e}')
    else:
        print(f'{model_name}: ARQUIVO NÃO ENCONTRADO')