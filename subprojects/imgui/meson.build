project('imgui', 'cpp', version: '1.93.0', license: 'MIT',
        default_options: ['cpp_std=c++17', 'warning_level=0'])

sdl3 = dependency('sdl3', version: '>=3.2.0')

inc = include_directories('.', 'backends')
imgui = static_library('imgui',
  'imgui.cpp',
  'imgui_draw.cpp',
  'imgui_tables.cpp',
  'imgui_widgets.cpp',
  'backends/imgui_impl_sdl3.cpp',
  'backends/imgui_impl_sdlrenderer3.cpp',
  include_directories: inc,
  dependencies: sdl3,
  pic: true)

imgui_dep = declare_dependency(include_directories: inc, link_with: imgui,
                               dependencies: sdl3)
