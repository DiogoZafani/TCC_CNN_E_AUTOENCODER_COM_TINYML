# Detecção acústica de sirenes com TinyML

Projeto de TCC que compara uma CNN supervisionada e um Autoencoder de detecção de anomalias na ESP32-S3. A CNN foi treinada com exemplos de Sirene e Sons_Urbanos. O Autoencoder foi treinado para reconstruir Sons_Urbanos; no protocolo avaliado, um desvio desse padrão foi associado a Sirene.

## Arquivos principais

- `urbansound8k_pipeline.py`: preparação de dados e extração de características.
- `retrain_cnn_equal.py`: treinamento da CNN definitiva, com 846 amostras de cada classe no treinamento final.
- `runs/urbansound8k/retrain_autoencoder_v2.py`: treinamento do Autoencoder.
- `runs/urbansound8k/retrained_equal_cnn_v1/artifacts/`: CNN em FLOAT32 (`.keras`), INT8 (`.tflite`) e parâmetros de pré-processamento (`.npz`).
- `runs/urbansound8k/retrained_autoencoder_v2/artifacts/`: Autoencoder nos mesmos formatos e parâmetros de pré-processamento.
- `runs/urbansound8k/dashboard.py` e `usb_collector.py`: interface de monitoramento e comunicação serial USB.
- `runs/urbansound8k/physical_tests/*/firmware/`: códigos dos firmwares dos ensaios sincronizados.
- `runs/urbansound8k/continuous_*/firmware/`: versões posteriores para monitoramento contínuo, com as três janelas mais recentes.

Cada firmware traz seu `model_data.h` e o código de MFCC. São necessárias bibliotecas externas para compilá-lo, incluindo ArduinoJson, MQTT e a biblioteca `TCCTFLM` compatível com o projeto. A cópia local desta biblioteca, usada nos testes, está em `Implementacao_ESP32/build/libraries/TCCTFLM` na máquina de desenvolvimento; ela não está incluída aqui. A compilação em outra máquina exige providenciar uma versão compatível e suas dependências. As versões exatas das dependências Python não estão fixadas.

## Dados e processamento

A base de treinamento e teste digital foi o [UrbanSound8K](https://www.kaggle.com/datasets/chrisfilo/urbansound8k). A classe original `siren` corresponde a Sirene, e as outras classes foram reunidas como Sons_Urbanos. O ensaio acústico utilizou [Emergency Vehicle Siren Sounds](https://www.kaggle.com/datasets/vishnu0399/emergency-vehicle-siren-sounds). Os áudios não estão incluídos; consulte as condições de uso de cada base.

A entrada usa áudio mono a 16 kHz, janela de 3 segundos, FFT de 480 pontos, salto de 240 amostras e 20 MFCCs, com formato 20 × 199 × 1. O Autoencoder usa CMN; a CNN definitiva não usa.

## Dashboard

Instale as dependências de `requirements.txt` em um ambiente Python e execute na raiz:

```bash
python -m streamlit run runs/urbansound8k/dashboard.py --server.address 127.0.0.1 --server.port 8501
```

Acesse `http://127.0.0.1:8501` e conecte a ESP32 por USB. Eventos sem confirmação humana não entram nas métricas confirmadas. O banco de dados local não integra este repositório.

## Observações

Os arquivos `secrets.example.h` são exemplos sem credenciais. Mantenha eventuais credenciais em `secrets.h`, fora do Git. Os códigos sincronizados correspondem ao protocolo dos ensaios; a versão contínua usa uma regra temporal deslizante e não representa uma nova validação de precisão. A reprodução acústica realizada no TCC não constitui validação em trânsito real.
