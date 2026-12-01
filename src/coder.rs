// ── Constants ────────────────────────────────────────────────────────────────
#[rustfmt::skip]
const PRECISION: u64 = 32;
#[rustfmt::skip]
const HALF:      u64 = 1 << (PRECISION - 1);
#[rustfmt::skip]
const QUARTER:   u64 = 1 << (PRECISION - 2);
#[rustfmt::skip]
const MAX_RANGE: u64 = 0xFFFF_FFFF;

// ── Types ────────────────────────────────────────────────────────────────────
#[rustfmt::skip]
pub(crate) struct ArithmeticEncoder {
    low:             u64,
    high:            u64,
    pending_bits:    usize,
    buffer:          Vec<u8>,
    current_byte:    u8,
    bits_in_current: u32,
}

#[rustfmt::skip]
pub(crate) struct ArithmeticDecoder {
    data:       Vec<u8>,
    byte_pos:   usize,
    bit_buffer: u8,
    bits_left:  u32,
    low:        u64,
    high:       u64,
    value:      u64,
}

// ── Impls ────────────────────────────────────────────────────────────────────
impl ArithmeticEncoder {
    pub(crate) fn new() -> Self {
        Self {
            low: 0,
            high: MAX_RANGE,
            pending_bits: 0,
            buffer: Vec::new(),
            current_byte: 0,
            bits_in_current: 0,
        }
    }

    pub(crate) fn encode_symbol(&mut self, cdf: &[u32], symbol: usize) {
        let total = u64::from(cdf[cdf.len() - 1]);
        let range = self.high - self.low + 1;
        let symbol_low = u64::from(cdf[symbol]);
        let symbol_high = u64::from(cdf[symbol + 1]);

        self.high = self.low + (range * symbol_high) / total - 1;
        self.low += (range * symbol_low) / total;

        loop {
            if self.high < HALF {
                self.output_bit(0);
                self.low <<= 1;
                self.high = (self.high << 1) | 1;
            } else if self.low >= HALF {
                self.output_bit(1);
                self.low = (self.low - HALF) << 1;
                self.high = ((self.high - HALF) << 1) | 1;
            } else if self.low >= QUARTER && self.high < 3 * QUARTER {
                self.pending_bits += 1;
                self.low = (self.low - QUARTER) << 1;
                self.high = ((self.high - QUARTER) << 1) | 1;
            } else {
                break;
            }
        }

        self.low &= MAX_RANGE;
        self.high &= MAX_RANGE;
    }

    pub(crate) fn finish(mut self) -> Vec<u8> {
        self.pending_bits += 1;
        if self.low < QUARTER {
            self.output_bit(0);
        } else {
            self.output_bit(1);
        }
        while self.bits_in_current != 0 {
            self.write_bit(0);
        }
        self.buffer
    }

    fn write_bit(&mut self, bit: u8) {
        self.current_byte = (self.current_byte << 1) | bit;
        self.bits_in_current += 1;
        if self.bits_in_current == 8 {
            self.buffer.push(self.current_byte);
            self.current_byte = 0;
            self.bits_in_current = 0;
        }
    }

    fn output_bit(&mut self, bit: u8) {
        self.write_bit(bit);
        for _ in 0..self.pending_bits {
            self.write_bit(1 - bit);
        }
        self.pending_bits = 0;
    }
}

impl ArithmeticDecoder {
    pub(crate) fn new(data: Vec<u8>) -> Self {
        let mut decoder = Self {
            data,
            byte_pos: 0,
            bit_buffer: 0,
            bits_left: 0,
            low: 0,
            high: MAX_RANGE,
            value: 0,
        };
        for _ in 0..PRECISION {
            decoder.value = (decoder.value << 1) | u64::from(decoder.read_bit());
        }
        decoder
    }

    pub(crate) fn decode_symbol(&mut self, cdf: &[u32]) -> usize {
        let total = u64::from(cdf[cdf.len() - 1]);
        let range = self.high - self.low + 1;
        let scaled = ((self.value - self.low + 1) * total - 1) / range;

        let symbol = cdf[1..].partition_point(|&entry| u64::from(entry) <= scaled);

        let symbol_low = u64::from(cdf[symbol]);
        let symbol_high = u64::from(cdf[symbol + 1]);
        self.high = self.low + (range * symbol_high) / total - 1;
        self.low += (range * symbol_low) / total;

        loop {
            if self.high < HALF {
                self.low <<= 1;
                self.high = (self.high << 1) | 1;
                self.value = (self.value << 1) | u64::from(self.read_bit());
            } else if self.low >= HALF {
                self.low = (self.low - HALF) << 1;
                self.high = ((self.high - HALF) << 1) | 1;
                self.value = ((self.value - HALF) << 1) | u64::from(self.read_bit());
            } else if self.low >= QUARTER && self.high < 3 * QUARTER {
                self.low = (self.low - QUARTER) << 1;
                self.high = ((self.high - QUARTER) << 1) | 1;
                self.value = ((self.value - QUARTER) << 1) | u64::from(self.read_bit());
            } else {
                break;
            }
        }

        self.low &= MAX_RANGE;
        self.high &= MAX_RANGE;
        self.value &= MAX_RANGE;
        symbol
    }

    fn read_bit(&mut self) -> u8 {
        if self.bits_left == 0 {
            if self.byte_pos < self.data.len() {
                self.bit_buffer = self.data[self.byte_pos];
                self.byte_pos += 1;
                self.bits_left = 8;
            } else {
                return 0;
            }
        }
        self.bits_left -= 1;
        (self.bit_buffer >> self.bits_left) & 1
    }
}
