# Person detection at 224x224

Classifies 20 built-in color photos as "person" or "no person" on a Pico 2 and
prints the results over USB. No camera is needed.

The model is the MobileNetV2 person detector from
[Wake Vision](https://github.com/harvard-edge/Wake_Vision) (Apache-2.0). As
published, it asks TensorFlow Lite Micro for 1,215,024 bytes of RAM, and the
RP2350 has 520 KB. `person_detect_224.tflite` is the same model rewritten by
`tigris export` from [TiGrIS](https://github.com/raws-labs/tigris), which
computes the large layers in row bands. It uses 381,108 bytes of tensor arena,
returns the same outputs and does 8.75% more multiply-accumulates.

## Build

The example is part of the project and builds for boards with an RP2350:

```bash
mkdir build
cd build
cmake .. -DPICO_BOARD=pico2_w    # or pico2
make person_detection_224
```

Copy the `.uf2` file to the board and open its USB serial port. On a Pico 2 W:

```
Person detection, 224x224 RGB
Tensor arena: 381108 of 393216 bytes used
scaffold         no person  person  21%  wrong  (1726 ms)
builder          person     person  97%  right  (1726 ms)
cyclist          person     person  63%  right  (1726 ms)
...
18 of 20 photos right
```

## Convert the model

```bash
pip install tigris-ml
curl -LO https://raw.githubusercontent.com/harvard-edge/Wake_Vision/241fca74e10f5c71a18faed7821d81eb16601654/model_zoo/wv_quality_mobilenetv2.tflite
tigris export wv_quality_mobilenetv2.tflite -o person_detect_224.tflite
```

To see the original model fail, copy `wv_quality_mobilenetv2.tflite` over
`person_detect_224.tflite` and build again:

```
Failed to resize buffer. Requested: 1215024, available 339912, missing: 875112
AllocateTensors() failed
```

## Photos

`photos.yuv` holds the photos, scaled to 224x224. All are from Wikimedia Commons
and released under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/).
The first ten show people.

| Photo | Author |
|---|---|
| [scaffold](https://commons.wikimedia.org/wiki/File:Construction_workers_in_Iran_01.jpg) | Mostafameraji |
| [builder](https://commons.wikimedia.org/wiki/File:Construction_workers_in_Iran_13.jpg) | Mostafameraji |
| [cyclist](https://commons.wikimedia.org/wiki/File:Man_riding_a_bicycle_in_a_snowstorm_in_Quebec_city,_Quebec,_Canada.jpg) | Wilfredor |
| [skier](https://commons.wikimedia.org/wiki/File:Skier_on_a_slope_%28Unsplash%29.jpg) | Leon Christopher |
| [fisherman](https://commons.wikimedia.org/wiki/File:Fisherman_in_a_Wooden_Boat_on_Calm_Waters.jpg) | Bejov590 |
| [hikers](https://commons.wikimedia.org/wiki/File:Hikers_climbing_Mount_Cameroon_Mountain.jpg) | Ecobrown |
| [fruit seller](https://commons.wikimedia.org/wiki/File:Old_House_fruit_seller_from_Valencia.jpg) | Wilfredor |
| [cook](https://commons.wikimedia.org/wiki/File:Failatu_Abdul_Razak_%28Chef_Faila%29.jpg) | OJjnr |
| [bass player](https://commons.wikimedia.org/wiki/File:Bassplayer_on_stage.jpg) | Levi Damasceno |
| [reader](https://commons.wikimedia.org/wiki/File:Woman_reading_a_book_on_lap_%28Unsplash%29.jpg) | Prasanna Kumar |
| [lighthouse](https://commons.wikimedia.org/wiki/File:Vieste_Lighthouse_01.jpg) | Bernard Gagnon |
| [seats](https://commons.wikimedia.org/wiki/File:Chairs,_blue_bottle,_Generalife,_Granada,_Spain.jpg) | Jebulon |
| [cat](https://commons.wikimedia.org/wiki/File:Young_tabby_cat_keeping_watch.jpg) | W.carter |
| [dog](https://commons.wikimedia.org/wiki/File:Dog_in_Chacachacare.jpg) | Wilfredor |
| [sheep](https://commons.wikimedia.org/wiki/File:Sheep_in_Mongolia_01.jpg) | Bernard Gagnon |
| [pots](https://commons.wikimedia.org/wiki/File:Kitchen_from_Northeast_Brazil.jpg) | Wilfredor |
| [car](https://commons.wikimedia.org/wiki/File:Chevrolet_car_in_Quebec_city.jpg) | Wilfredor |
| [bicycle](https://commons.wikimedia.org/wiki/File:Fixed_bollard_bicycle_stand.jpg) | Jeroen Hoek |
| [pomegranate](https://commons.wikimedia.org/wiki/File:Punica_granatum_fruit_Grenade.jpg) | Jebulon |
| [barn](https://commons.wikimedia.org/wiki/File:G%C3%A5seberg_Sheep_Farm.jpg) | W.carter |
