// Copyright 2026 FastLabs Developers
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Standard `std::io::{Read, Write}` streaming adapters.

use std::fmt;
use std::io;
use std::io::Read;
use std::io::Write;
use std::mem;
use std::thread;

use crate::Codec;
use crate::DecodeSliceError;
use crate::Decoder;
use crate::Encoder;
use crate::codec::sealed::Profile;

const BUF_LEN: usize = 1024;
const MAX_DECODED_QUANTUM: usize = 5;

/// A [`Write`] adapter that encodes written bytes with profile `C`.
///
/// Dropping this adapter performs no I/O and discards pending input and buffered
/// output. Call [`finish`](Self::finish) or [`try_finish`](Self::try_finish) to
/// complete the stream, or opt into best-effort finalization on drop with
/// [`auto_finish`](Self::auto_finish).
///
/// # Examples
///
/// ```
/// use std::io::Write;
///
/// use bases::Base64;
/// use bases::io::EncoderWriter;
///
/// let mut encoder = EncoderWriter::<Base64, _>::new(Vec::new());
/// encoder.write_all(b"hello").unwrap();
/// let encoded = encoder.finish().unwrap();
/// assert_eq!(encoded, b"aGVsbG8=");
/// ```
pub struct EncoderWriter<C: Codec, W: Write> {
    encoder: Encoder<C>,
    writer: W,
    output: [u8; BUF_LEN],
    output_pos: usize,
    output_len: usize,
    finishing: bool,
}

impl<C: Codec, W: Write + fmt::Debug> fmt::Debug for EncoderWriter<C, W> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EncoderWriter")
            .field("writer", &self.writer)
            .field("finishing", &self.finishing)
            .finish_non_exhaustive()
    }
}

impl<C: Codec, W: Write> EncoderWriter<C, W> {
    /// Creates a new encoding writer wrapping `writer`.
    #[must_use]
    pub fn new(writer: W) -> Self {
        Self {
            encoder: Encoder::new(),
            writer,
            output: [0; BUF_LEN],
            output_pos: 0,
            output_len: 0,
            finishing: false,
        }
    }

    /// Borrows the underlying writer.
    #[must_use]
    pub fn get_ref(&self) -> &W {
        &self.writer
    }

    /// Mutably borrows the underlying writer.
    ///
    /// Writing directly to the inner writer may corrupt the encoded stream.
    #[must_use]
    pub fn get_mut(&mut self) -> &mut W {
        &mut self.writer
    }

    /// Returns the underlying writer without performing any I/O.
    ///
    /// Discards pending input and buffered encoded output.
    #[must_use]
    pub fn into_inner(self) -> W {
        self.writer
    }

    /// Ends input and writes all remaining encoded bytes, including any padding.
    ///
    /// Once called, nonempty writes fail with [`io::ErrorKind::BrokenPipe`].
    /// This never flushes the underlying writer. After success, repeated calls
    /// succeed without performing I/O.
    ///
    /// # Errors
    ///
    /// Returns the write error or [`io::ErrorKind::WriteZero`] if the writer
    /// makes no progress. Retry to resume at the first unwritten byte.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::io;
    /// use std::io::Write;
    ///
    /// use bases::Base64;
    ///
    /// let mut output = [0; 4];
    /// let mut empty = [];
    /// let mut encoder = Base64::encoder_writer(&mut empty[..]);
    /// encoder.write_all(b"f")?;
    /// assert_eq!(
    ///     encoder.try_finish().unwrap_err().kind(),
    ///     io::ErrorKind::WriteZero
    /// );
    /// *encoder.get_mut() = &mut output;
    /// encoder.try_finish()?;
    /// assert!(encoder.into_inner().is_empty());
    /// assert_eq!(&output, b"Zg==");
    /// # Ok::<(), io::Error>(())
    /// ```
    pub fn try_finish(&mut self) -> io::Result<()> {
        self.finishing = true;
        if self.encoder.finish_output_len() > 0 {
            // The input cap in write leaves room for one more quantum whenever
            // there is pending input, even after a partial write.
            let encoded_len = mem::take(&mut self.encoder)
                .finish(&mut self.output[self.output_len..])
                .expect("encoder scratch buffer must fit one final quantum")
                .len();
            self.output_len += encoded_len;
        }
        self.flush_encoded()
    }

    /// Completes the stream and returns the underlying writer without flushing it.
    ///
    /// # Errors
    ///
    /// On error, drops both writers without further I/O. Use
    /// [`try_finish`](Self::try_finish) to retry or [`into_inner`](Self::into_inner)
    /// to recover the underlying writer.
    pub fn finish(mut self) -> io::Result<W> {
        self.try_finish()?;
        Ok(self.into_inner())
    }

    /// Opts into best-effort finalization on drop. See [`AutoFinishEncoderWriter`]
    /// for when finalization is skipped.
    ///
    /// # Examples
    ///
    /// ```
    /// use std::io::Write;
    ///
    /// use bases::Base64;
    ///
    /// let mut output = Vec::new();
    /// {
    ///     let mut encoder = Base64::encoder_writer(&mut output).auto_finish();
    ///     encoder.write_all(b"fo").unwrap();
    /// }
    /// assert_eq!(output, b"Zm8=");
    /// ```
    #[must_use]
    pub fn auto_finish(self) -> AutoFinishEncoderWriter<C, W> {
        AutoFinishEncoderWriter {
            encoder: self,
            panicked: false,
            last_io_errored: false,
        }
    }

    fn flush_encoded(&mut self) -> io::Result<()> {
        while self.output_pos < self.output_len {
            let remaining = &self.output[self.output_pos..self.output_len];
            match self.writer.write(remaining) {
                Ok(0) => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "failed to write whole encoded buffer",
                    ));
                }
                Ok(written) => {
                    self.output_pos += written;
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }

        self.output_pos = 0;
        self.output_len = 0;
        Ok(())
    }
}

impl<C: Codec, W: Write> Write for EncoderWriter<C, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        if self.finishing {
            return Err(io::Error::new(
                io::ErrorKind::BrokenPipe,
                "cannot write input after finalization has started",
            ));
        }

        self.flush_encoded()?;

        let saved_encoder = self.encoder.clone();
        let max_quanta = BUF_LEN / C::Profile::ENCODED_QUANTUM;
        let max_input = max_quanta * C::Profile::INPUT_QUANTUM - self.encoder.pending_len();
        let chunk_len = buf.len().min(max_input);
        let encoded_len = self
            .encoder
            .update(&buf[..chunk_len], &mut self.output)
            .expect("encoder scratch buffer must fit one input chunk")
            .len();

        if encoded_len == 0 {
            return Ok(chunk_len);
        }

        loop {
            match self.writer.write(&self.output[..encoded_len]) {
                Ok(0) => {
                    self.encoder = saved_encoder;
                    return Ok(0);
                }
                Ok(written) => {
                    if written < encoded_len {
                        self.output_pos = written;
                        self.output_len = encoded_len;
                    }
                    return Ok(chunk_len);
                }
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) => {
                    self.encoder = saved_encoder;
                    return Err(error);
                }
            }
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flush_encoded()?;
        self.writer.flush()
    }
}

/// An [`EncoderWriter`] that attempts to finish the stream on drop.
///
/// Created by [`EncoderWriter::auto_finish`]. Drop ignores I/O errors and skips
/// finalization if the underlying writer panicked or the thread is unwinding.
/// It also skips finalization if the last nonempty write or flush failed,
/// including a write that returned zero. Empty writes leave this status unchanged.
pub struct AutoFinishEncoderWriter<C: Codec, W: Write> {
    encoder: EncoderWriter<C, W>,
    panicked: bool,
    last_io_errored: bool,
}

impl<C: Codec, W: Write + fmt::Debug> fmt::Debug for AutoFinishEncoderWriter<C, W> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AutoFinishEncoderWriter")
            .field("encoder", &self.encoder)
            .finish_non_exhaustive()
    }
}

impl<C: Codec, W: Write> AutoFinishEncoderWriter<C, W> {
    /// Borrows the underlying writer.
    #[must_use]
    pub fn get_ref(&self) -> &W {
        self.encoder.get_ref()
    }

    /// Mutably borrows the underlying writer.
    ///
    /// Writing directly to the inner writer may corrupt the encoded stream.
    #[must_use]
    pub fn get_mut(&mut self) -> &mut W {
        self.encoder.get_mut()
    }
}

impl<C: Codec, W: Write> Write for AutoFinishEncoderWriter<C, W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        let was_panicked = self.panicked;
        self.panicked = true;
        let result = self.encoder.write(buf);
        self.panicked = was_panicked;
        self.last_io_errored = matches!(result, Err(_) | Ok(0));
        result
    }

    fn flush(&mut self) -> io::Result<()> {
        let was_panicked = self.panicked;
        self.panicked = true;
        let result = self.encoder.flush();
        self.panicked = was_panicked;
        self.last_io_errored = result.is_err();
        result
    }
}

impl<C: Codec, W: Write> Drop for AutoFinishEncoderWriter<C, W> {
    fn drop(&mut self) {
        if !self.panicked && !self.last_io_errored && !thread::panicking() {
            let _ = self.encoder.try_finish();
        }
    }
}

/// A [`Read`] adapter that decodes input bytes read from an underlying reader
/// using profile `C`.
///
/// # Examples
///
/// ```
/// use std::io::Read;
///
/// use bases::Base64;
/// use bases::io::DecoderReader;
///
/// let mut decoder = DecoderReader::<Base64, _>::new(&b"aGVsbG8="[..]);
/// let mut decoded = Vec::new();
/// decoder.read_to_end(&mut decoded).unwrap();
/// assert_eq!(decoded, b"hello");
/// ```
pub struct DecoderReader<C: Codec, R: Read> {
    reader: R,
    decoder: Option<Decoder<C>>,
    encoded: [u8; BUF_LEN],
    encoded_pos: usize,
    encoded_len: usize,
    decoded: [u8; MAX_DECODED_QUANTUM],
    decoded_pos: usize,
    decoded_len: usize,
    eof: bool,
}

impl<C: Codec, R: Read + fmt::Debug> fmt::Debug for DecoderReader<C, R> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecoderReader")
            .field("reader", &self.reader)
            .field("eof", &self.eof)
            .finish_non_exhaustive()
    }
}

impl<C: Codec, R: Read> DecoderReader<C, R> {
    /// Creates a new decoding reader wrapping `reader`.
    #[must_use]
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            decoder: Some(Decoder::new()),
            encoded: [0; BUF_LEN],
            encoded_pos: 0,
            encoded_len: 0,
            decoded: [0; MAX_DECODED_QUANTUM],
            decoded_pos: 0,
            decoded_len: 0,
            eof: false,
        }
    }

    /// Borrows the underlying reader.
    #[must_use]
    pub fn get_ref(&self) -> &R {
        &self.reader
    }

    /// Mutably borrows the underlying reader.
    ///
    /// Reading directly from the inner reader may corrupt the decoded stream.
    #[must_use]
    pub fn get_mut(&mut self) -> &mut R {
        &mut self.reader
    }

    /// Unwraps the reader, discarding any buffered encoded or decoded bytes.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader
    }
}

impl<C: Codec, R: Read> Read for DecoderReader<C, R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }

        loop {
            if self.decoded_pos < self.decoded_len {
                let available = self.decoded_len - self.decoded_pos;
                let to_copy = available.min(buf.len());
                buf[..to_copy]
                    .copy_from_slice(&self.decoded[self.decoded_pos..self.decoded_pos + to_copy]);
                self.decoded_pos += to_copy;
                return Ok(to_copy);
            }

            if self.decoder.is_none() {
                return Ok(0);
            }

            if self.encoded_pos == self.encoded_len {
                if self.eof {
                    let decoder = self.decoder.take().expect("checked above");
                    match decoder.finish(&mut self.decoded) {
                        Ok(final_bytes) => {
                            self.decoded_pos = 0;
                            self.decoded_len = final_bytes.len();
                            if self.decoded_len == 0 {
                                return Ok(0);
                            }
                            continue;
                        }
                        Err(finish_error) => {
                            let (error, decoder) = finish_error.into_parts();
                            self.decoder = Some(decoder);
                            return Err(decode_error_to_io(error));
                        }
                    }
                }

                match self.reader.read(&mut self.encoded) {
                    Ok(0) => {
                        self.eof = true;
                        continue;
                    }
                    Ok(read) => {
                        self.encoded_pos = 0;
                        self.encoded_len = read;
                    }
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) => return Err(error),
                }
            }

            let decoder = self.decoder.as_mut().expect("checked above");
            let input_quantum = C::Profile::INPUT_QUANTUM;
            let encoded_quantum = C::Profile::ENCODED_QUANTUM;
            let pending_len = decoder.pending_len();
            let available_encoded = self.encoded_len - self.encoded_pos;

            if buf.len() < input_quantum {
                let needed = encoded_quantum - pending_len;
                let take = available_encoded.min(needed);
                let written = decoder
                    .update(
                        &self.encoded[self.encoded_pos..self.encoded_pos + take],
                        &mut self.decoded,
                    )
                    .map_err(decode_error_to_io)?
                    .len();
                self.encoded_pos += take;
                if written > 0 {
                    self.decoded_pos = 0;
                    self.decoded_len = written;
                }
            } else {
                let max_quanta = buf.len() / input_quantum;
                let max_encoded = max_quanta
                    .saturating_mul(encoded_quantum)
                    .saturating_sub(pending_len);
                let take = available_encoded.min(max_encoded);
                let written = decoder
                    .update(
                        &self.encoded[self.encoded_pos..self.encoded_pos + take],
                        buf,
                    )
                    .map_err(decode_error_to_io)?
                    .len();
                self.encoded_pos += take;
                if written > 0 {
                    return Ok(written);
                }
            }
        }
    }
}

fn decode_error_to_io(error: DecodeSliceError) -> io::Error {
    match error {
        DecodeSliceError::Decode(error) => io::Error::new(io::ErrorKind::InvalidData, error),
        other => io::Error::new(io::ErrorKind::InvalidData, other),
    }
}
