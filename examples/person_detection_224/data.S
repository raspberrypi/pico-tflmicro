.section .rodata
.balign 16
.global g_model
g_model:
.incbin "person_detect_224.tflite"
.global g_photos
g_photos:
.incbin "photos.yuv"
