# Coffee Fruit Detection with YOLOv11-seg

Este projeto utiliza um modelo de segmentação **YOLOv11 (small)** treinado para detectar e contar frutos de café em imagens de campo aberto. A solução é empacotada em um container Docker com uma API FastAPI, permitindo fácil implantação em qualquer ambiente com Docker.

---

## 📊 Contexto e Resultados

Os frutos de café são pequenos e muitas vezes se sobrepõem, exigindo um modelo robusto. Neste projeto, as imagens de treino foram obtidas principalmente de vídeos do YouTube, o que impactou a qualidade e a variabilidade dos dados. Como consequência, os resultados **não atingiram o desempenho esperado**, especialmente em condições de iluminação variável e ocultação dos frutos.

Apesar disso, o pipeline desenvolvido (treinamento, inferência, API e containerização) está funcional e pode ser facilmente adaptado para outros datasets de melhor qualidade.

---

## 🗂️ Estrutura do Projeto

.
├── app/ # Código da API FastAPI
│ ├── main.py # Endpoints e lógica de processamento
│ └── model.py # Classe CoffeeDetector
├── data/
│ ├── imagens_testes/ # Coloque aqui as imagens para teste
│ └── Resultados_testes/ # Resultados gerados (imagens anotadas)
├── models/
│ └── best.pt # Modelo treinado (pesos)
├── scripts/
│ └── processar_imagens.py # Script de processamento em lote
├── training/
│ └── train.py # Código de treinamento (Roboflow)
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
├── run_tests.sh # Script para executar o processamento em lote
└── README.md

---

## 🚀 Como Executar

### Pré‑requisitos

- Docker e Docker Compose instalados
- (Opcional) GPU com suporte a CUDA para inferência mais rápida

### Passos

1. **Clone o repositório**

   ```bash
   git clone https://github.com/johnknevescarrijo/Projeto_contagem_frutos_de_cafe.git
   cd Projeto_contagem_frutos_de_cafe

Inicie o container da API

bash
docker-compose up -d
A API estará disponível em http://localhost:8000 e a documentação interativa em http://localhost:8000/docs.

Execute o processamento em lote

bash
./run_tests.sh
As imagens anotadas serão salvas em data/Resultados_testes/.

Comandos alternativos
Processar uma única imagem via API:

bash
curl -X POST http://localhost:8000/detect -F "file=@data/imagens_testes/imagem.jpg" --output resultado.jpg
Parar os containers:

bash
docker-compose down
🏋️ Treinamento do Modelo
O treinamento foi realizado usando o dataset do Roboflow (johnk1004/deteccao_de_frutos_de_cafe). O script utilizado está em training/train.py.

Para reproduzir o treinamento (com os mesmos parâmetros):

bash
cd training
python train.py --roboflow
Nota: O modelo base foi o yolov8s-seg.pt (equivalente ao YOLOv11 small). O treinamento utilizou imgsz=1024, batch=8, epochs=100 e técnicas de data augmentation (mosaic, mixup, rotação, etc.) para lidar com a pequena escala dos frutos.

☁️ Implantação em Nuvem (Em Breve)
A API está pronta para ser implantada em qualquer provedor de nuvem (AWS, GCP, Azure, etc.). O plano é empacotar a imagem Docker e usar um serviço de orquestração (ex.: Kubernetes, ECS) para expor o endpoint publicamente.

🔍 Melhorias Futuras
Coletar um dataset de maior qualidade com imagens de campo real.

Utilizar técnicas de pós‑processamento para melhorar a contagem.

Adicionar um endpoint /detect-batch para processamento assíncrono.

Implementar autenticação na API.

📄 Licença
Este projeto é distribuído sob a licença MIT.


Este README cobre todos os pontos solicitados de forma clara e profissional. Adapte conforme necessário.

