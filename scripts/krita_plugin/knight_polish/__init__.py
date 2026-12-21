# KNIGHT Polish Krita extension (registered pykrita plugin).
# Mirrors Krita's own krita_script_starter: the plugin loader injects
# `Krita` and `Scripter` into this module's globals.
from .knight_polish import KnightPolishExtension, _marker

_marker("init")
Scripter.addExtension(KnightPolishExtension(Krita.instance()))
