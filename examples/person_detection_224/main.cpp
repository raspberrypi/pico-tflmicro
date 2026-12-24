#include <cstdint>
#include <cstdio>

#include "pico/stdlib.h"
#include "photos.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

extern "C" const uint8_t g_model[];

namespace {

constexpr int kSize = 224;
constexpr int kPersonIndex = 1;

constexpr int kTensorArenaSize = 384 * 1024;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];

uint8_t clamp(int value) {
  return value < 0 ? 0 : value > 255 ? 255 : value;
}

// Photos are stored as YCbCr with half-resolution color to fit in flash.
void WriteInput(const uint8_t* photo, uint8_t* rgb) {
  const uint8_t* luma = photo;
  const uint8_t* blue = luma + kSize * kSize;
  const uint8_t* red = blue + kSize * kSize / 4;
  for (int row = 0; row < kSize; ++row) {
    for (int col = 0; col < kSize; ++col) {
      const int color = row / 2 * (kSize / 2) + col / 2;
      const int y = *luma++;
      const int cb = blue[color] - 128;
      const int cr = red[color] - 128;
      *rgb++ = clamp(y + ((359 * cr) >> 8));
      *rgb++ = clamp(y - ((88 * cb + 183 * cr) >> 8));
      *rgb++ = clamp(y + ((454 * cb) >> 8));
    }
  }
}

}  // namespace

int main() {
  stdio_init_all();
  while (!stdio_usb_connected()) {
    sleep_ms(100);
  }

  static tflite::MicroMutableOpResolver<10> op_resolver;
  op_resolver.AddAdd();
  op_resolver.AddConcatenation();
  op_resolver.AddConv2D();
  op_resolver.AddDepthwiseConv2D();
  op_resolver.AddFullyConnected();
  op_resolver.AddMean();
  op_resolver.AddPad();
  op_resolver.AddQuantize();
  op_resolver.AddSlice();
  op_resolver.AddSoftmax();

  static tflite::MicroInterpreter interpreter(
      tflite::GetModel(g_model), op_resolver, tensor_arena, kTensorArenaSize);
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    while (true) {
      printf("AllocateTensors() failed\n");
      sleep_ms(5000);
    }
  }
  printf("Person detection, 224x224 RGB\n");
  printf("Tensor arena: %u of %d bytes used\n",
         static_cast<unsigned>(interpreter.arena_used_bytes()),
         kTensorArenaSize);

  while (true) {
    int correct = 0;
    for (int i = 0; i < kPhotoCount; ++i) {
      // Written before every run: the input shares the arena with activations.
      WriteInput(g_photos + i * kPhotoBytes, interpreter.input(0)->data.uint8);
      const uint32_t start = time_us_32();
      if (interpreter.Invoke() != kTfLiteOk) {
        printf("Invoke() failed\n");
        return 1;
      }
      const uint32_t elapsed_ms = (time_us_32() - start) / 1000;
      const uint8_t* scores = interpreter.output(0)->data.uint8;
      const int score = scores[kPersonIndex];
      const bool person = score > scores[1 - kPersonIndex];
      const bool expected = i < kPersonPhotoCount;
      correct += person == expected;
      printf("%-16s %-9s  person %3d%%  %s  (%lu ms)\n", kPhotoNames[i],
             person ? "person" : "no person", (score * 100 + 128) / 256,
             person == expected ? "right" : "wrong",
             static_cast<unsigned long>(elapsed_ms));
    }
    printf("%d of %d photos right\n\n", correct, kPhotoCount);
    sleep_ms(5000);
  }
}
