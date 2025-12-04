import joblib
import os

print('Corrigindo modelos...')

models = ['breakout_expert.joblib', 'trend_expert.joblib', 'gating_system.joblib']

for model_name in models:
    model_path = f'artifacts/{model_name}'
    if os.path.exists(model_path):
        try:
            # Carregar dados do modelo
            model_data = joblib.load(model_path)
            print(f'\nProcessando {model_name}:')
            print(f'  Tipo atual: {type(model_data)}')
            
            if isinstance(model_data, dict):
                # Extrair o modelo principal
                if 'calibrated_model' in model_data and model_data['calibrated_model'] is not None:
                    main_model = model_data['calibrated_model']
                    print(f'  Usando modelo calibrado: {type(main_model)}')
                elif 'model' in model_data:
                    main_model = model_data['model']
                    print(f'  Usando modelo base: {type(main_model)}')
                else:
                    print(f'  ERRO: Não encontrou modelo válido')
                    continue
                
                # Verificar se tem predict_proba
                if hasattr(main_model, 'predict_proba'):
                    print(f'   predict_proba disponível')
                    
                    # Salvar apenas o modelo principal
                    backup_path = f'artifacts/{model_name}.backup'
                    os.rename(model_path, backup_path)
                    print(f'  Backup criado: {backup_path}')
                    
                    joblib.dump(main_model, model_path)
                    print(f'   Modelo corrigido salvo')
                else:
                    print(f'   predict_proba não disponível no modelo')
            else:
                print(f'  Modelo já está no formato correto')
                
        except Exception as e:
            print(f'  ERRO: {e}')
    else:
        print(f'{model_name}: ARQUIVO NÃO ENCONTRADO')

print('\n Correção concluída!')