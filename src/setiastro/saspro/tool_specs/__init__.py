# src/setiastro/saspro/tool_specs/__init__.py
"""
Tool descriptions for tools that are not image-in/image-out (kind "file" and
"header"). Pure data: no Qt, no numpy, no engine import, so the command line can
build its parsers from them without loading anything heavy. Import the module
you need (`tool_specs.cc`, `tool_specs.solve`); importing registers it in
`ops.tool_registry.OTHER_TOOLS`.
"""
