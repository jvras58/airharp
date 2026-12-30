# airharp

Uma harpa de ar tocada pela webcam. Faça uma pinça com as duas mãos para esticar uma corda no ar, solte para ela ficar lá e passe o dedo por ela para tocar.

## Como funciona

1. **Rastreamento:** o [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) acha 21 pontos por mão, cerca de 11 ms por quadro.
2. **Criar corda:** faça a pinça com as duas mãos para começar uma corda. Quando soltar, ela fica parada no ar.
3. **Nota:** o comprimento da corda escolhe a nota, e corda mais longa soa mais grave. São 24 notas de uma escala de 5 notas (C, D, Eb, G, Ab), a partir de C2.
4. **Tocar:** a corda toca quando a ponta de um dedo atravessa ela. A velocidade do dedo define o volume e o brilho do som.
   **Apagar:** ligue a borracha com a tecla `e`, feche a mão e passe o punho sobre a corda. Ela some soltando faíscas.
5. **Som:** não usa samples. Cada corda é sintetizada com o algoritmo [Karplus-Strong](https://en.wikipedia.org/wiki/Karplus%E2%80%93Strong_string_synthesis) (1983) em numpy e tocada ao vivo com `sounddevice`.
6. **Gráficos:** OpenCV desenha as cordas com brilho, a vibração depois de cada toque, as faíscas e o painel de rastreamento.

## Requisitos

- Python 3.12+ e [uv](https://docs.astral.sh/uv/)
- Uma webcam
- PortAudio, para o áudio:

```bash
sudo apt install libportaudio2
```

## Rodando

```bash
uv sync
uv run main.py
```

Na primeira execução, o modelo `hand_landmarker.task` (cerca de 8 MB) é baixado para `models/`.

| Gesto | Ação |
|-------|------|
| pinça com as duas mãos, afastar e soltar | cria uma corda |
| ponta do dedo atravessando a corda | toca |
| punho fechado sobre a corda, com a borracha ligada | apaga aquela corda |

| Tecla | Ação |
|-------|------|
| `e` | liga ou desliga a borracha |
| `c` | apaga todas as cordas |
| `h` | mostra ou esconde o esqueleto das mãos |
| `p` | mostra ou esconde o painel de log |
| `m` | mostra ou esconde o menu de teclas |
| `q` / `Esc` | sai |

## Configuração

Todos os valores ficam em [`airharp/config/settings.py`](airharp/config/settings.py) e são validados pelo pydantic. Para mudar qualquer um, use variáveis de ambiente com o prefixo `AIRHARP_` e `__` entre o grupo e o campo, ou um arquivo `.env` na raiz:

```bash
AIRHARP_CAMERA__INDEX=1 AIRHARP_SYNTH__DECAY=0.998 uv run main.py
```

O [`.env.example`](.env.example) lista todas as variáveis com os valores padrão:

```bash
cp .env.example .env
```

| Grupo | Exemplos |
|-------|----------|
| `CAMERA` | `INDEX`, `WIDTH`, `HEIGHT`, `MIRROR` |
| `TRACKING` | `DETECTION_CONFIDENCE`, `TRACKING_CONFIDENCE` |
| `HARP` | `SCALE`, `NOTE_COUNT`, `BASE_FREQUENCY`, `PINCH_START`, `PINCH_RELEASE`, `MIN_SPEED`, `FULL_SPEED`, `ERASER_RADIUS` |
| `SYNTH` | `SAMPLE_RATE`, `DECAY`, `MAX_SECONDS`, `BLOCK_SIZE` |
| `PARTICLES` | `PER_PLUCK`, `IDLE_RATE`, `GRAVITY`, `LIFETIME`, `CAPACITY` |
| `DISPLAY` | `SHOW_HANDS`, `SHOW_PANEL`, `SHOW_MENU` |

## Estrutura

```
main.py                       ponto de entrada e loop principal
airharp/
  config/settings.py          configuração (pydantic-settings)
  tracking/hands.py           detecção das mãos e modelo Hand
  instrument/
    scale.py                  escala e comprimento → nota
    geometry.py               cruzamento de segmentos
    harp.py                   cordas, pinça, toques e borracha
  sound/
    synth.py                  síntese Karplus-Strong
    mixer.py                  saída de áudio com várias vozes
  graphics/
    strings.py                cordas com brilho e vibração
    particles.py              sistema de faíscas
    overlay.py                esqueleto da mão, anel da borracha e painel
    scene.py                  monta o quadro final com bloom
tests/                        testes sem câmera nem placa de som
```

## Desenvolvimento

```bash
uv run ruff format .
uv run ruff check .
uv run pytest
```
