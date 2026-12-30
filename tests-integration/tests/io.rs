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

use std::io;
use std::io::Read;
use std::io::Write;
use std::panic;
use std::panic::AssertUnwindSafe;

use bases::Base64;
use bases::DecodeError;
use bases::io::EncoderWriter;

#[test]
fn encoder_writer_handles_drop_and_into_inner() {
    let mut inner = ScriptedWriter {
        writes: vec![Ok(2), Ok(2)].into_iter(),
        ..Default::default()
    };
    {
        let mut writer = Base64::encoder_writer(&mut inner);
        writer.write_all(b"foob").unwrap();
    }
    assert_eq!(inner.bytes, b"Zm");

    inner.bytes.clear();
    let mut writer = EncoderWriter::<Base64, _>::new(inner);
    writer.write_all(b"foob").unwrap();
    let inner = writer.into_inner();
    assert_eq!(inner.bytes, b"Zm");
    assert_eq!(inner.flushes, 0);
}

#[test]
fn decoder_reader_repeats_the_finalization_error_at_eof() {
    let mut reader = Base64::decoder_reader(&b"Zg"[..]);
    let mut buf = [0; 3];
    for _ in 0..2 {
        let err = reader.read(&mut buf).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert_eq!(
            err.get_ref().and_then(|e| e.downcast_ref::<DecodeError>()),
            Some(&DecodeError::InvalidLength { length: 2 })
        );
    }
}

#[derive(Default)]
struct ScriptedWriter {
    write_calls: usize,
    flushes: usize,
    writes: std::vec::IntoIter<io::Result<usize>>,
    bytes: Vec<u8>,
}

impl Write for ScriptedWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write_calls += 1;
        let count = self.writes.next().unwrap_or(Ok(buf.len()))?.min(buf.len());
        self.bytes.extend_from_slice(&buf[..count]);
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.flushes += 1;
        Ok(())
    }
}

#[test]
fn writer_retries_a_failed_quantum_without_consuming_pending_input() {
    for failure in [Ok(0), Err(io::Error::from(io::ErrorKind::WouldBlock))] {
        let inner = ScriptedWriter {
            writes: vec![failure].into_iter(),
            ..Default::default()
        };
        let mut writer = Base64::encoder_writer(inner);
        assert_eq!(writer.write(b"f").unwrap(), 1);
        match writer.write(b"oo") {
            Ok(count) => assert_eq!(count, 0),
            Err(error) => assert_eq!(error.kind(), io::ErrorKind::WouldBlock),
        }
        assert_eq!(writer.write(b"oo").unwrap(), 2);
        assert_eq!(writer.finish().unwrap().bytes, b"Zm9v");
    }
}

#[test]
fn writer_retries_buffered_output_without_duplicating_accepted_input() {
    let inner = ScriptedWriter {
        writes: vec![Ok(2), Err(io::Error::from(io::ErrorKind::WouldBlock))].into_iter(),
        ..Default::default()
    };
    let mut writer = Base64::encoder_writer(inner);
    assert_eq!(writer.write(b"foo").unwrap(), 3);
    assert_eq!(
        writer.write(b"bar").unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    assert_eq!(writer.write(b"bar").unwrap(), 3);
    assert_eq!(writer.finish().unwrap().bytes, b"Zm9vYmFy");
}

#[test]
fn try_finish_resumes_combined_output_and_keeps_input_closed() {
    let inner = ScriptedWriter {
        writes: vec![
            Ok(2),
            Ok(3),
            Err(io::ErrorKind::WouldBlock.into()),
            Ok(1),
            Ok(0),
        ]
        .into_iter(),
        ..Default::default()
    };
    let mut writer = Base64::encoder_writer(inner);
    writer.write_all(b"foob").unwrap();
    assert_eq!(
        writer.try_finish().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    // The second write spans the buffered "9v" and the first byte of "Yg==".
    assert_eq!(writer.get_ref().bytes, b"Zm9vY");
    assert_eq!(writer.write(&[]).unwrap(), 0);
    assert_eq!(
        writer.write(b"a").unwrap_err().kind(),
        io::ErrorKind::BrokenPipe
    );
    assert_eq!(
        writer.try_finish().unwrap_err().kind(),
        io::ErrorKind::WriteZero
    );
    assert_eq!(writer.get_ref().bytes, b"Zm9vYg");
    assert_eq!(writer.get_ref().flushes, 0);

    writer.flush().unwrap();
    assert_eq!(writer.get_ref().bytes, b"Zm9vYg==");
    assert_eq!(
        writer.write(b"a").unwrap_err().kind(),
        io::ErrorKind::BrokenPipe
    );
    let calls = writer.get_ref().write_calls;
    writer.try_finish().unwrap();
    writer.try_finish().unwrap();
    assert_eq!(writer.get_ref().write_calls, calls);
    let inner = writer.into_inner();
    assert_eq!(inner.bytes, b"Zm9vYg==");
    assert_eq!(inner.flushes, 1);
}

#[test]
fn try_finish_resumes_on_a_replacement_writer() {
    let mut first = [0; 2];
    let mut second = [0; 2];
    let mut writer = Base64::encoder_writer(&mut first[..]);
    writer.write_all(b"f").unwrap();
    assert_eq!(
        writer.try_finish().unwrap_err().kind(),
        io::ErrorKind::WriteZero
    );
    *writer.get_mut() = &mut second;
    writer.try_finish().unwrap();
    assert!(writer.into_inner().is_empty());
    assert_eq!(&first, b"Zg");
    assert_eq!(&second, b"==");
}

#[test]
fn finish_propagates_errors_without_retrying_on_drop() {
    fn encode(inner: &mut ScriptedWriter) -> Result<(), Box<dyn std::error::Error>> {
        let mut writer = Base64::encoder_writer(inner);
        writer.write_all(b"f")?;
        writer.finish()?;
        Ok(())
    }

    let mut inner = ScriptedWriter {
        writes: vec![Ok(1), Err(io::ErrorKind::WouldBlock.into())].into_iter(),
        ..Default::default()
    };
    let error = encode(&mut inner)
        .unwrap_err()
        .downcast::<io::Error>()
        .unwrap();
    assert_eq!(error.kind(), io::ErrorKind::WouldBlock);
    assert_eq!(inner.bytes, b"Z");
    assert_eq!(inner.flushes, 0);
}

#[test]
fn auto_finish_completes_a_stream_through_dyn_write() {
    let mut output = ScriptedWriter::default();
    drop(Base64::encoder_writer(&mut output).auto_finish());
    assert_eq!(output.write_calls, 0);
    {
        let mut writer: Box<dyn Write + '_> =
            Box::new(Base64::encoder_writer(&mut output).auto_finish());
        let stream: &mut dyn Write = &mut *writer;
        stream.write_all(b"fo").unwrap();
    }
    assert_eq!(output.bytes, b"Zm8=");
}

#[test]
fn auto_finish_skips_failed_or_stalled_writes_until_progress() {
    for (failure, kind) in [
        (Ok(0), io::ErrorKind::WriteZero),
        (
            Err(io::ErrorKind::WouldBlock.into()),
            io::ErrorKind::WouldBlock,
        ),
    ] {
        let mut inner = ScriptedWriter {
            writes: vec![failure].into_iter(),
            ..Default::default()
        };
        let mut writer = Base64::encoder_writer(&mut inner).auto_finish();
        writer.write_all(b"f").unwrap();
        assert_eq!(writer.write_all(b"oo").unwrap_err().kind(), kind);
        assert_eq!(writer.write(&[]).unwrap(), 0);
        drop(writer);
        assert!(inner.bytes.is_empty());
    }

    let mut inner = ScriptedWriter::default();
    let mut writer = Base64::encoder_writer(&mut inner).auto_finish();
    writer.get_mut().writes = vec![Err(io::ErrorKind::WouldBlock.into())].into_iter();
    assert_eq!(
        writer.write(b"foob").unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    writer.write_all(b"foob").unwrap();
    assert_eq!(writer.get_ref().bytes, b"Zm9v");
    drop(writer);
    assert_eq!(inner.bytes, b"Zm9vYg==");
}

#[test]
fn auto_finish_skips_finalization_after_a_failed_flush() {
    let mut inner = ScriptedWriter {
        writes: vec![Ok(2), Err(io::ErrorKind::WouldBlock.into())].into_iter(),
        ..Default::default()
    };
    let mut writer = Base64::encoder_writer(&mut inner).auto_finish();
    writer.write_all(b"foob").unwrap();
    assert_eq!(
        writer.flush().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
    drop(writer);
    assert_eq!(inner.bytes, b"Zm");
}

#[test]
fn auto_finish_does_not_retry_a_panicking_writer() {
    struct PanickingWriter(usize);

    impl Write for PanickingWriter {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            self.0 += 1;
            panic!("write failed");
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    let mut inner = PanickingWriter(0);
    let mut writer = Base64::encoder_writer(&mut inner).auto_finish();
    let result = panic::catch_unwind(AssertUnwindSafe(|| writer.write(b"foob")));
    assert!(result.is_err());
    writer.flush().unwrap();
    drop(writer);
    assert_eq!(inner.0, 1);
}

#[test]
fn auto_finish_does_not_pad_a_truncated_stream_during_unwinding() {
    let mut output = Vec::new();
    let result = panic::catch_unwind(AssertUnwindSafe(|| {
        let mut writer = Base64::encoder_writer(&mut output).auto_finish();
        writer.write_all(b"foob").unwrap();
        panic!("input interrupted");
    }));
    assert!(result.is_err());
    assert_eq!(output, b"Zm9v");
}
