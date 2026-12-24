# The model needs 372 KiB of RAM, more than the RP2040 has.
if(NOT PICO_PLATFORM MATCHES "^rp2350")
  return()
endif()

add_executable(person_detection_224
  ${CMAKE_CURRENT_LIST_DIR}/main.cpp
  ${CMAKE_CURRENT_LIST_DIR}/data.S
)

# The assembler finds the model and the photos here.
target_include_directories(person_detection_224 PRIVATE ${CMAKE_CURRENT_LIST_DIR})
set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/data.S PROPERTIES OBJECT_DEPENDS
  "${CMAKE_CURRENT_LIST_DIR}/person_detect_224.tflite;${CMAKE_CURRENT_LIST_DIR}/photos.yuv")

target_link_libraries(person_detection_224 pico-tflmicro)

pico_enable_stdio_usb(person_detection_224 1)
pico_enable_stdio_uart(person_detection_224 0)

pico_add_extra_outputs(person_detection_224)
