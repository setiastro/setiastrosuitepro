# src/setiastro/saspro/tool_specs/__init__.py
"""
Tool descriptions: one light module per tool that has moved onto the tool layer.
Pure data (name, options, aliases): no Qt, no numpy, no engine import, so the
command line can build its parsers from them without loading anything heavy.
Image-in/image-out tools are listed in `tool_cores.TOOL_MODULES`, which imports
their declaration at start-up; importing one registers it in `ops.tool_registry.TOOLS`.
Tools that are not image-in/image-out (`tool_specs.cc`, `tool_specs.solve`) are
imported by their command line and register in `OTHER_TOOLS`.
"""
