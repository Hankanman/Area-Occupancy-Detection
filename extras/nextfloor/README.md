# Occupancy sensors for NextFloor

`aod.sensors.json` is a furniture pack for
[NextFloor](https://github.com/therealMRBK/NextFloor): simple, unbranded models
of the sensors Area Occupancy Detection learns from, plus Bluetooth proxies and
a smart home hub. It is data only, with names in English and German.

It is not part of the integration and HACS does not install it.

## Import it

1. Download `aod.sensors.json`.
2. In NextFloor, open **Extensions** > **Furniture packs**.
3. Press **Import pack files …** and choose the file.

The models appear in the editor's furniture library under **Occupancy sensors**.
Importing a newer release replaces the old one; models already on your plan
stay.

## Link a model to its entity

Select the model on the plan and choose the entity in the field named below.

| Model | Sits | Field | Entity to choose |
| --- | --- | --- | --- |
| Motion sensor (wall) | wall, 2.15 m | **State from** | its motion `binary_sensor` |
| Motion sensor (corner) | corner, 2.15 m | **State from** | its motion `binary_sensor` |
| Motion sensor (ceiling) | ceiling | **State from** | its motion `binary_sensor` |
| Presence sensor mmWave (wall) | wall, 1.5 m | **State from** | its occupancy `binary_sensor` |
| Presence sensor mmWave (shelf) | on furniture | **State from** | its occupancy `binary_sensor` |
| Door and window contact | wall, 1.85 m | **State from** | its door or window `binary_sensor` |
| Pressure sensor mat (bed) | 0.58 m, on a bed | **State from** | its occupancy `binary_sensor` |
| Pressure sensor pad (seat) | 0.48 m, on a seat | **State from** | its occupancy `binary_sensor` |
| Vibration sensor | on furniture | **State from** | its vibration `binary_sensor` |
| Temperature and humidity sensor | wall, 1.4 m | **Device temperature** | its temperature `sensor` (shown on the plan) |
| Light level sensor | wall, 1.6 m | **State from** | its illuminance `sensor` |
| Bluetooth proxy (plug-in) | wall, 0.3 m | **State from** | any sensor or switch of the proxy itself, such as its status or Wi-Fi signal |
| Bluetooth proxy (shelf) | on furniture | **State from** | any sensor or switch of the proxy itself, such as its status or Wi-Fi signal |
| Smart home hub | on furniture | **State from** | any sensor or switch of the hub itself, such as its status |

- A model linked with **State from** glows while the entity is on. Pick a colour
  under it to tint the whole model, which is much easier to see on a small
  sensor. A numeric sensor, such as a light level, never glows.
- For a proxy, don't pick one of Bermuda's **Distance to** sensors: those belong
  to the phone or tag being followed.
- Release 1 of this pack also showed a **Device (switch, plug …)** and a **Power
  sensor** field on the proxies and the hub. The first doesn't list connectivity
  entities, so release 2 leaves both out. If you filled them in, set them to none
  before you import release 2: the links would stay, with no field to clear them.
- The bed mat and the seat pad are set to the height of NextFloor's own bed and
  armchair. Change **Height above the floor (m)** for other
  furniture.
- "On furniture" models stand on a table, desk, sideboard or worktop under them,
  and on the floor anywhere else. For a shelf, set
  **Height above the floor (m)** yourself.
- The thick line on a model in the plan is its front. Turn a corner sensor by
  45° so that its pointed back fits into the corner.
- The models are drawn about one and a half times life size, so that you can
  still see and select them.

## Change a model

The models are described in `build_pack.py`. Edit it, raise `release`, then run:

```bash
python3 extras/nextfloor/build_pack.py
```

`tests/test_nextfloor_pack.py` checks that the JSON matches the script and stays
within NextFloor's limits.
