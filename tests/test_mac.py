# SPDX-FileCopyrightText: 2026 Luis A. Ruiz <luisan00@hotmail.com>
# SPDX-License-Identifier: LGPL-2.1-only
"""FCS, data whitening and MAC header, against the examples of IEEE 802.15.4 and frames of
known content."""

import unittest

from rf_helpers import mac
from rf_helpers.sunfsk import pn9


def bits_to_octets(text):
    """Octets from bits written in the order they are sent (b0 first, least significant)."""
    b = [int(c) for c in text.replace(" ", "")]
    return bytes(sum(b[8 * i + j] << j for j in range(8)) for i in range(len(b) // 8))


def with_fcs(body, fcs_16=True):
    n = 2 if fcs_16 else 4
    return body + (mac.crc16(body) if fcs_16 else mac.crc32(body)).to_bytes(n, "little")


ACK = bits_to_octets("0100 0000 0000 0000 0101 0110")      # the MHR of the examples of 7.2.11


class TestStandard(unittest.TestCase):
    def test_pn9(self):
        """17.2.3: the first 30 bits of the PN9 once it is enabled."""
        self.assertEqual("".join(map(str, pn9(30))), "000011110111000010110011011011")

    def test_fcs_16(self):
        """7.2.11: the 2-octet FCS of the example Ack."""
        self.assertEqual(mac.crc16(ACK).to_bytes(2, "little"),
                         bits_to_octets("0010 0111 1001 1110"))

    def test_fcs_32(self):
        """7.2.11: the 4-octet FCS of the same Ack, padded to 4 octets for the calculation."""
        self.assertEqual(mac.crc32(ACK).to_bytes(4, "little"),
                         bits_to_octets("0101 1101 0010 1001 1111 1010 0010 1000"))

    def test_check(self):
        for fcs_16 in (True, False):
            good = with_fcs(ACK, fcs_16)
            self.assertTrue(mac.fcs_ok(good, fcs_16))
            bad = bytes([good[0] ^ 0x10]) + good[1:]
            self.assertFalse(mac.fcs_ok(bad, fcs_16))
        self.assertFalse(mac.fcs_ok(b"\x02", True))


class TestHeader(unittest.TestCase):
    def test_ack(self):
        h = mac.parse(with_fcs(ACK), True)
        self.assertEqual((h.type_name, h.version, h.seq, h.length), ("ack", 0, 0x6A, 3))
        self.assertEqual((h.dst, h.src, h.dst_pan, h.src_pan), (None, None, None, None))

    def test_data_2006_extended(self):
        """Data, AR, PAN ID compression, extended addresses: the header of RIOT's pings."""
        fc = 1 | 1 << 5 | 1 << 6 | 3 << 10 | 1 << 12 | 3 << 14
        dst, src = bytes(range(1, 9)), bytes(range(11, 19))
        body = fc.to_bytes(2, "little") + bytes([7]) + b"\x23\x00" + dst + src + b"hello"
        h = mac.parse(with_fcs(body), True)
        self.assertEqual((h.type_name, h.version, h.seq, h.ar, h.pending), ("data", 1, 7, True,
                                                                            False))
        self.assertEqual((h.dst_pan, h.src_pan, h.length), (0x0023, None, 21))
        self.assertEqual(mac.address(h.dst, h.dst_mode), "08:07:06:05:04:03:02:01")
        self.assertEqual(mac.address(h.src, h.src_mode), "12:11:10:0f:0e:0d:0c:0b")

    def test_short_two_pans(self):
        fc = 1 | 2 << 10 | 1 << 12 | 2 << 14
        body = fc.to_bytes(2, "little") + b"\x09\x34\x12\xcd\xab\x78\x56\x01\x00"
        h = mac.parse(with_fcs(body), True)
        self.assertEqual((h.dst_pan, h.dst, h.src_pan, h.src, h.length),
                         (0x1234, 0xABCD, 0x5678, 0x0001, 11))
        self.assertEqual(mac.address(h.dst, h.dst_mode), "0xabcd")

    def test_2015_rules(self):
        """Frame version 2: sequence number suppression and the PAN IDs of Table 7-2."""
        # both extended and PAN ID compression: no PAN ID at all
        fc = 1 | 1 << 6 | 1 << 8 | 3 << 10 | 2 << 12 | 3 << 14
        h = mac.parse(with_fcs(fc.to_bytes(2, "little") + bytes(16)), True)
        self.assertEqual((h.seq, h.dst_pan, h.src_pan, h.length), (None, None, None, 18))
        # short destination only, no compression: the destination PAN ID is there
        fc = 1 | 2 << 10 | 2 << 12
        h = mac.parse(with_fcs(fc.to_bytes(2, "little") + b"\x05\x23\x00\xff\xff"), True)
        self.assertEqual((h.seq, h.dst_pan, h.dst, h.src, h.length), (5, 0x23, 0xFFFF, None, 7))
        # short and extended, compression: destination PAN ID only
        fc = 1 | 1 << 6 | 2 << 10 | 2 << 12 | 3 << 14
        h = mac.parse(with_fcs(fc.to_bytes(2, "little") + bytes(13)), True)
        self.assertEqual((h.dst_pan, h.src_pan, h.length), (0, None, 15))

    def test_security_and_ies(self):
        # security level 5, key identifier mode 1, with a frame counter: 1 + 4 + 1 octets
        fc = 1 | 1 << 3 | 2 << 10 | 1 << 12 | 2 << 14 | 1 << 6
        sec = bytes([5 | 1 << 3]) + bytes(4) + b"\x01"
        body = fc.to_bytes(2, "little") + b"\x01\x23\x00\x02\x00\x03\x00" + sec + b"x" * 8
        h = mac.parse(with_fcs(body, False), False)
        self.assertEqual((h.security, h.length), (True, 9 + 6))
        # version 2 with a header IE of 3 octets and a Header Termination 1
        fc = 1 | 1 << 9 | 2 << 10 | 2 << 12 | 2 << 14 | 1 << 6
        ie = (3 | 0x1A << 7).to_bytes(2, "little") + b"abc" + (mac.HT1 << 7).to_bytes(2, "little")
        body = fc.to_bytes(2, "little") + b"\x01\x23\x00\x02\x00\x03\x00" + ie + b"pay"
        h = mac.parse(with_fcs(body), True)
        self.assertEqual((h.ie_present, h.length, h.complete), (True, 9 + 7, True))

    def test_short_and_other_formats(self):
        fc = 1 | 3 << 10 | 1 << 12 | 3 << 14 | 1 << 6
        h = mac.parse(with_fcs(fc.to_bytes(2, "little") + b"\x01\x23"), True)
        self.assertFalse(h.complete)
        self.assertIsNone(mac.parse(with_fcs(b"\x05\x00\x01"), True))      # multipurpose
        self.assertIsNone(mac.parse(b"\x01\x00", True))


if __name__ == "__main__":
    unittest.main()
