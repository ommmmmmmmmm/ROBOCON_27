cmake_minimum_required(VERSION 3.8)
project(robocon_bot)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch urdf worlds
  DESTINATION share/${PROJECT_NAME}
)

install(
  PROGRAMS scripts/keyboard_teleop.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME keyboard_teleop
)

install(
  PROGRAMS scripts/auto_earth_transfer.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME auto_earth_transfer
)

install(
  PROGRAMS scripts/auto_builder.py
  DESTINATION lib/${PROJECT_NAME}
  RENAME auto_builder
)

ament_package()
