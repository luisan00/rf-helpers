# rf-helpers

Recopilación de herramientas propias para medir en el aire radios **IEEE 802.15.4** con un **SDR** para capturar, encontrar las tramas y medir tiempos (ACK, CSMA-CA).
Pensadas para quien pruebe drivers de RIOT con cualquier SDR que tenga módulo de SoapySDR

## Principios

- La captura y el análisis van por separado y se comunican con ficheros SigMF, así que el análisis no depende del SDR
- Ninguna medida cruza muestras perdidas. Si el SDR da hora de hardware se sabe cuántas faltan, y si no la da, como la HackRF, la grabación lo indica
- Los tiempos siguen las referencias de IEEE 802.15.4, citadas por número de sección
- Las grabaciones no guardan nada que identifique el equipo, como su número de serie
- La alimentación del puerto de antena queda apagada salvo que se pida

## Estructura

```
rf_helpers/
  sigmf.py      lectura y escritura de SigMF
  capture.py    captura con SoapySDR, también en segundo plano para una interfaz gráfica
  hackrf.py     ficheros de hackrf_transfer como SigMF, sin copiarlos
  channel.py    quita la continua y baja el canal a 0 Hz
  bursts.py     ráfagas y envolvente de potencia
  sunfsk.py     demodulación SUN FSK de 2 niveles sin FEC
  ack.py        tiempo del ACK
  csma.py       backoff de CSMA-CA y modelo de 6.3.2.1
  plot.py       figuras de la envolvente, del ACK y del backoff
  live.py       espectro, cascada y envolvente de lo que llega en vivo
  gui.py        ventana en vivo con pyqtgraph
  progress.py   progreso y cancelación
  cli.py        la orden rfh
tests/          pruebas con señales sintéticas de tiempos conocidos
```

## Formato de las capturas

- Cada grabación son dos ficheros, `<nombre>.sigmf-data` y `<nombre>.sigmf-meta` (SigMF 1.2.6)
- Se guardan en 8 bits con signo (ci8) cuando el SDR las da así, como la HackRF, y en coma flotante (cf32_le) si no
- Un salto en `core:global_index` marca muestras perdidas, y `rfh:discontinuity` las marca cuando no se sabe cuántas
- La extensión `rfh` guarda ganancias, ancho de banda, ajustes del equipo e integridad (`timestamps`, `overflows` o `unchecked`)
- Las capturas de hackrf_transfer se usan tal cual, con `core:dataset` apuntando al fichero

## Órdenes

Necesita Python 3.10 o más y numpy. Para capturar hace falta además el enlace de Python de SoapySDR (`python3-soapysdr` en Debian y Ubuntu), para las figuras matplotlib (`pip install .[plot]`) y para la ventana pyqtgraph con PyQt6 (`python3-pyqt6` y `pyqt6-dev-tools` en Debian y Ubuntu, y `pip install .[gui]`). `pip install .` instala la orden `rfh`

```
rfh devices                      SDR que ve SoapySDR, sin números de serie
rfh capture <nombre> ...         graba de un SDR
rfh import-hackrf <fichero.iq>   usa una captura de hackrf_transfer
rfh info <grabación>             resumen de una grabación
rfh convert <grabación> <copia>  copia, entera o un trozo, en SigMF conforme o en WAV para SDR++
rfh bursts <grabación>           ráfagas, en CSV
rfh envelope <grabación>         envolvente de potencia, en CSV
rfh ack <grabación> ...          tiempo del ACK en SUN FSK, en CSV
rfh csma <grabación> ...         retardo tras cada ventana ocupada, en CSV
rfh csma-model ...               probabilidad de abandonar y ajuste del modelo
rfh plot-envelope <grabación>    figura de la envolvente con el ruido y el umbral
rfh plot-ack <csv> ...           figura del ACK, una columna por CSV de rfh ack
rfh plot-csma <csv> ...          histograma del retardo por CSV de rfh csma, y el modelo
rfh gui                          ventana en vivo con espectro, cascada, envolvente y grabación
```

`rfh <orden> --help` explica cada una. Así se midió el ACK de RIOT-OS/RIOT#23216 en el canal 5, con la HackRF sintonizada 500 kHz por encima

```
rfh capture ack --device driver=hackrf --freq 865.725M --rate 4M --seconds 4 \
    --gain AMP=0 --gain LNA=16 --gain VGA=20
rfh ack ack --channel 865.225M --symbol-rate 200k --mod-index 1 --ack-preamble-octets 5
```

Y el backoff de RIOT-OS/RIOT#23285, con otra radio ocupando el canal en ventanas

```
rfh csma backoff --channel 2450M --bandwidth 2.5M --frame-us 680:710 --frame-min-db 30
rfh csma-model --max-be 5 --k-us 1777 --window-us 5000 10000 20000
```

## Licencia

Licenciado bajo los terminos de la [GNU Lesser General Public License (LGPL) version 2.1](LICENSE) tal como fue publicada por la Free Software Foundation (FSF)
