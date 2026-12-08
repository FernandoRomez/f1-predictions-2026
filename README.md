# Predicciones F1 2026

Pronósticos probabilísticos de Fórmula 1: probabilidad de victoria, podio y puntos de cada piloto, más una simulación del campeonato. Todas las métricas son walk-forward: cada carrera se predice solo con las carreras anteriores.

Inspirado en [mar-antaya/2025_f1_predictions](https://github.com/mar-antaya/2025_f1_predictions). Es una reescritura desde cero, sin código compartido.

![Pronóstico de Abu Dabi 2026](results/2026_23_yas_marina.png)

## GP de Abu Dabi: pronóstico previo a la qualy

El pronóstico previo a la qualy dejaba a Antonelli como favorito; Hadjar hizo la pole.

| Piloto | Equipo | Victoria | Podio |
|---|---|---:|---:|
| ANT | mercedes | 32.7% | 76.1% |
| RUS | mercedes | 27.3% | 72.6% |
| VER | red_bull | 25.0% | 68.9% |
| NOR | mclaren | 11.7% | 50.4% |
| PIA | mclaren | 1.4% | 13.0% |

**Resultado real:** ganó Verstappen desde el 4.º puesto —el pronóstico le daba 25.0% y lo dejaba tercero—, con Piastri 2.º y Antonelli 3.º. Hadjar, desde la pole, acabó 8.º.

## Resultado anterior: GP de Qatar

Ganó Antonelli desde el 2.º puesto, con 13.4% de probabilidad en el pronóstico previo a la qualy. Verstappen, el favorito (65.9%), salió 6.º y acabó 4.º. Del podio previsto (VER, ANT, NOR) solo se cumplió Antonelli: Russell (31.3% de podio) fue 2.º y Piastri (11.6%) 3.º.

Jolpica todavía no publica los tiempos de la qualy de Qatar, así que de momento esta carrera solo tiene pronóstico sin qualy.

| Pos. | Piloto | Salida | Victoria prevista | Podio previsto |
|---:|---|---:|---:|---:|
| 1 | ANT | 2 | 13.4% | 73.5% |
| 2 | RUS | 1 | 2.4% | 31.3% |
| 3 | PIA | 4 | 0.7% | 11.6% |
| 4 | VER | 6 | 65.9% | 86.1% |
| 5 | NOR | 3 | 16.0% | 73.1% |
| 6 | HAM | 9 | 0.6% | 8.6% |

Antes, en Brasil ganó Norris desde la pole y en Las Vegas, Verstappen desde la pole.

## Estado del modelo

- **Configuración:** los hiperparámetros están versionados en `src/f1pred/config.json`. Los de simulación y el blend se eligieron con `scripts/tune.py` usando solo 2023-2024.
- **Blend con la parrilla:** existe (`blend_alpha`), pero el ajuste ciego eligió `1.0`, así que está apagado. Con qualy, `f1pred predict` aplica el valor de `blend_alpha`; sin qualy nunca se aplica, porque la parrilla no se conoce.
- **Campeonato:** incluye incidentes por carrera y problemas estructurales por coche. Esos parámetros son priores a criterio, no ajustados a datos.

## Backtest

Tabla del periodo 2025-2026 (47 carreras, tras la qualy). Esas carreras no se usaron en el ajuste de la configuración 2.2.0, pero sí se vieron al diseñar el modelo y al evaluar versiones anteriores, así que no son un test totalmente ciego. De México a Abu Dabi 2026 son la excepción: se corrieron después de fijar la configuración.

| Método | Log-loss | Brier | Ganador | Spearman |
|---|---:|---:|---:|---:|
| **Modelo con qualy** | **0.965** | **0.492** | 59.6% | **0.682** |
| Solo parrilla | 1.254 | 0.553 | **66.0%** | 0.651 |
| Modelo sin qualy | 1.599 | 0.755 | 38.3% | 0.610 |
| Solo forma del piloto | 1.908 | 0.828 | 27.7% | 0.590 |

En log-loss y Brier, menor es mejor. Con bootstrap pareado al 90%, el modelo con qualy supera a la parrilla en log-loss (diferencia -0.289, de -0.466 a -0.129). En ganadores y Brier la diferencia no es concluyente. El detalle está en `results/backtest*.csv`.

## Campeonato

**Antonelli es campeón:** cierra la temporada con 442 puntos, 101 más que Verstappen (341). Les siguen Russell (294), Norris (284) y Hamilton (283).

`f1pred championship` escribe la probabilidad de título en `results/2026_championship.csv`. `title_lo` y `title_hi` miden el error de muestreo Monte Carlo, no la incertidumbre del modelo.

## Variables

- **Forma:** piloto y equipo a corto y largo plazo, comparación con el compañero y posiciones ganadas.
- **Qualy:** parrilla, diferencia con la pole, forma en qualy y penalizaciones.
- **Circuito:** historial de piloto y equipo, adelantamientos, abandonos, paradas, altitud, tipo callejero y tasa de safety car.
- **Clima:** lluvia, temperatura y viento con Open-Meteo (archivo, pronóstico o normales climáticas), más rendimiento histórico en lluvia.
- **Fiabilidad y pits:** tasas de abandono, tiempo de pits, dispersión y longitud de stint por equipo.

La simulación añade ruido compartido entre compañeros, caos de carrera modulado por la tasa de SC/VSC del circuito, y más incertidumbre con lluvia. El campeonato incluye deriva de ritmo, sprints, incidentes correlacionados, problemas estructurales poco frecuentes y desempate por victorias.

Sin fuga de datos: un test modifica el resultado de una carrera y comprueba que sus variables previas no cambian. El reglamento de 2022 y 2026 reinicia la forma de los equipos.

## Uso

```bash
uv venv --python 3.13 && uv pip install -e ".[dev]"
.venv/bin/f1pred predict
.venv/bin/f1pred predict --round 20
.venv/bin/f1pred predict --grid "VER=5,ANT=4,LAW=9,LIN=8"  # sanciones de parrilla
.venv/bin/f1pred championship
.venv/bin/f1pred backtest
.venv/bin/python -m pytest
```

No necesita API keys. Los datos vienen de [Jolpica](https://github.com/jolpica/jolpica-f1), [Open-Meteo](https://open-meteo.com) y, para SC y ritmo por vuelta, [OpenF1](https://openf1.org).

## Reproducibilidad

- `uv.lock` fija las dependencias.
- `scripts/snapshot.py` genera `data_cache_hashes.json` con el SHA-256 de cada archivo de `data/`. Registra el estado local; la CI no lo compara.
- `scripts/tune.py` rehace el ajuste ciego de 2023-2024 (opción `--write` para volcar a `config.json`).
- `.github/workflows/ci.yml` corre `pytest` y `backtest`.

## Limitaciones

- El ritmo por vuelta y la degradación de neumático de OpenF1 2026 **existen** (`data.fetch_openf1_laps`) pero aún no se cablean como features: falta el mapeo estable circuito/piloto con lagging sin fuga para toda la serie. Es el siguiente paso natural.
- La tasa de SC/VSC por circuito es un prior histórico; `data.refresh_sc_rates` la puede refinar con OpenF1 (mejor esfuerzo).
- El entrenamiento usa el clima real, mientras que una carrera futura usa el pronóstico o la normal climática.
- Los parámetros de la cola del campeonato (incidentes, problema estructural) son priores razonables, no ajustados a datos.

## Licencia

MIT
