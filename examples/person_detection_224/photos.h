#ifndef PERSON_DETECTION_224_PHOTOS_H_
#define PERSON_DETECTION_224_PHOTOS_H_

#include <cstdint>

// The first kPersonPhotoCount photos show at least one person.
constexpr const char* kPhotoNames[] = {
    "scaffold",
    "builder",
    "cyclist",
    "skier",
    "fisherman",
    "hikers",
    "fruit seller",
    "cook",
    "bass player",
    "reader",
    "lighthouse",
    "seats",
    "cat",
    "dog",
    "sheep",
    "pots",
    "car",
    "bicycle",
    "pomegranate",
    "barn",
};
constexpr int kPhotoCount = sizeof(kPhotoNames) / sizeof(kPhotoNames[0]);
constexpr int kPersonPhotoCount = 10;

// 224x224 luma, then 112x112 blue and red color difference.
constexpr int kPhotoBytes = 224 * 224 * 3 / 2;

extern "C" const uint8_t g_photos[];

#endif  // PERSON_DETECTION_224_PHOTOS_H_
