"""
Directive packet format and helper utilities for CyGlobsGL.

Packet layout (8 bytes):
 byte 0: [ opcode:4 | flags:4 ]  (opcode in high nibble, flags low nibble)
 byte 1: object identifier (0-255)
 bytes 2-3: signed X parameter, Q8.8 fixed point (big-endian)
 bytes 4-5: signed Y parameter, Q8.8 fixed point
 bytes 6-7: signed Z parameter, Q8.8 fixed point
"""

from enum import IntEnum
from dataclasses import dataclass
import struct


class Opcode(IntEnum):
    SORT = 0x1
    TRANSLATE = 0x2
    ROTATE = 0x3
    SCALE = 0x4


@dataclass
class Directive:
    opcode: Opcode
    object_id: int = 0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    flags: int = 0

    def __repr__(self):
        return (
            f"Directive(opcode={self.opcode.name}, object_id={self.object_id}, "
            f"x={self.x}, y={self.y}, z={self.z}, flags={self.flags})"
        )


class DirectivePacket:
    SIZE = 8

    def __init__(self, directive: Directive):
        self.directive = directive

    @staticmethod
    def _float_to_q88(value: float) -> int:
        # Q8.8: multiply by 256 and round to nearest integer; store in signed 16-bit
        q = int(round(value * 256.0))
        if q < -32768 or q > 32767:
            raise ValueError(f"Value {value} out of range for Q8.8")
        return q

    @staticmethod
    def _q88_to_float(q: int) -> float:
        # q is signed 16-bit integer
        return float(q) / 256.0

    def pack(self) -> bytes:
        d = self.directive
        if not (0 <= d.object_id <= 0xFF):
            raise ValueError("object_id must be 0..255")
        if not (0 <= d.flags <= 0xF):
            raise ValueError("flags must be 0..15 (4 bits)")

        opcode_nibble = (int(d.opcode) & 0xF) << 4
        byte0 = opcode_nibble | (d.flags & 0xF)
        x_q = self._float_to_q88(d.x)
        y_q = self._float_to_q88(d.y)
        z_q = self._float_to_q88(d.z)
        # big-endian: >B B h h h  => 1,1,2,2,2 = 8 bytes
        packed = struct.pack(">B B h h h", byte0, d.object_id, x_q, y_q, z_q)
        return packed

    @classmethod
    def unpack(cls, raw: bytes) -> "DirectivePacket":
        if not isinstance(raw, (bytes, bytearray)):
            raise TypeError("raw must be bytes or bytearray")
        if len(raw) != cls.SIZE:
            raise ValueError(f"Directive packet must be exactly {cls.SIZE} bytes")

        byte0, object_id, x_q, y_q, z_q = struct.unpack(">B B h h h", raw)
        opcode_val = (byte0 >> 4) & 0xF
        flags = byte0 & 0xF

        try:
            opcode = Opcode(opcode_val)
        except ValueError:
            raise ValueError(f"Unknown opcode: 0x{opcode_val:X}")

        x = cls._q88_to_float(x_q)
        y = cls._q88_to_float(y_q)
        z = cls._q88_to_float(z_q)
        directive = Directive(opcode=opcode, object_id=object_id, x=x, y=y, z=z, flags=flags)
        return cls(directive)

    def hex(self) -> str:
        return self.pack().hex()

    @classmethod
    def from_bytes(cls, raw: bytes) -> "DirectivePacket":
        return cls.unpack(raw)
