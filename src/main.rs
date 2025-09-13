use rayon::prelude::*;
use rayon::ThreadPoolBuilder;
use rustacuda::launch;
use rustacuda::prelude::*;
use rustacuda::memory::DeviceBuffer;
use rustacuda::event::{Event, EventFlags};
use std::error::Error;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::time::Instant;
use std::ffi::CString;

fn load_augmented(path: &str) -> Result<(usize, Vec<f64>), Box<dyn Error>> {
    let f = File::open(path)?;
    let mut lines = BufReader::new(f).lines();
    let n_line = lines.next().ok_or("empty file")??;
    let n: usize = n_line.trim().parse()?;
    let mut mat = vec![0f64; n * (n + 1)];
    for i in 0..n {
        let line = lines.next().ok_or("not enough rows")??;
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() != n + 1 {
            return Err(format!("row {} has wrong number of columns", i).into());
        }
        for j in 0..(n + 1) {
            mat[i * (n + 1) + j] = parts[j].parse()?;
        }
    }
    Ok((n, mat))
}

// Sequential Gauss-Jordan (in-place on flattened augmented matrix)
fn gauss_jordan_seq(mat: &mut [f64], n: usize) -> Result<(), &'static str> {
    let width = n + 1;
    for k in 0..n {
        let pivot = mat[k * width + k];
        if pivot.abs() < 1e-12 {
            return Err("zero pivot (no pivoting implemented)");
        }
        // normalize pivot row
        for col in 0..width {
            mat[k * width + col] /= pivot;
        }
        // eliminate other rows
        for i in 0..n {
            if i == k { continue; }
            let factor = mat[i * width + k];
            for col in 0..width {
                mat[i * width + col] -= factor * mat[k * width + col];
            }
        }
    }
    Ok(())
}

// Parallel Gauss-Jordan using rayon (row updates in parallel)
fn gauss_jordan_parallel(mat: &mut [f64], n: usize, threads: usize) -> Result<(), &'static str> {
    let width = n + 1;
    // create local thread pool for fixed number of threads
    let pool = ThreadPoolBuilder::new().num_threads(threads).build().unwrap();

for k in 0..n {
    let pivot = mat[k * width + k];
    if pivot.abs() < 1e-12 {
        return Err("zero pivot (no pivoting implemented)");
    }

    // normalize pivot row
    for col in 0..width {
        mat[k * width + col] /= pivot;
    }

let width = n + 1;
// Копируем опорную строку в отдельный вектор
let pivot_row = mat[k * width..(k + 1) * width].to_vec();

mat.par_chunks_mut(width).enumerate().for_each(|(i, row)| {
    if i == k { return; }
    let factor = row[k];
    for col in 0..width {
        row[col] -= factor * pivot_row[col];
    }
});


}

    Ok(())
}

// GPU Gauss-Jordan using rustacuda and PTX kernels
fn gauss_jordan_gpu(mat_host: &mut [f64], n: usize) -> Result<(f64, f64), Box<dyn Error>> {
    // Initialize CUDA (assumes driver present)
    rustacuda::init(CudaFlags::empty())?;
    let device = Device::get_device(0)?;
    let _context = Context::create_and_push(ContextFlags::MAP_HOST | ContextFlags::SCHED_AUTO, device)?;

    // Create stream and events
    let stream = Stream::new(StreamFlags::NON_BLOCKING, None)?;
    let start_evt = Event::new(EventFlags::DEFAULT)?;
    let stop_evt = Event::new(EventFlags::DEFAULT)?;

    // Load module
let ptx = std::fs::read_to_string("gauss_jordan.ptx")?;
let cstr_ptx = std::ffi::CString::new(ptx)?;
let module = Module::load_from_string(cstr_ptx.as_c_str())?;



let fn_norm = module.get_function(&CString::new("normalize_row")?.as_c_str())?;
let fn_elim = module.get_function(&CString::new("eliminate_rows")?.as_c_str())?;

    // allocate device buffer and copy once (we measure H2D + kernel + D2H as total)
    let width = n + 1;
    let mut d_mat = DeviceBuffer::from_slice(&mat_host[..])?;

    let total_start = Instant::now();
    // Record kernel-only start event before any kernel launches
    start_evt.record(&stream)?;

    // loop over pivots
    for k in 0..n {
        // check pivot on host (optional) by copying pivot? for simplicity we skip checking and let division produce inf/nan if pivot zero
        // Launch normalize_row: 1D over columns
        let cols = width as u32;
        let block_x = 256u32;
        let grid_x = ((cols + block_x - 1) / block_x) as u32;
        unsafe {
            // normalize_row(double* mat, int n, int k)
            launch!(fn_norm<<<grid_x, block_x, 0, stream>>>(
                d_mat.as_device_ptr(),
                n as i32,
                k as i32
            ))?;
        }

        // synchronize to make pivot row normalized before elimination (could avoid sync using stream ordering)
        // but kernels in same stream are ordered, so not required. Keep it ordered.

        // Launch eliminate_rows: 2D grid: grid.y = n (rows), grid.x = ceil(width / block.x)
        let block_x2 = 256u32;
        let grid_x2 = ((width as u32 + block_x2 - 1) / block_x2) as u32;
        let grid_y2 = n as u32;
        // shared memory size: one double per block for factor
        let shmem_bytes = std::mem::size_of::<f64>() as u32;
        unsafe {
            launch!(fn_elim<<<(grid_x2, grid_y2, 1), (block_x2, 1, 1), shmem_bytes as u32, stream>>>(
                d_mat.as_device_ptr(),
                n as i32,
                k as i32
            ))?;
        }
    }

    // record stop event after all kernels
    stop_evt.record(&stream)?;
    // synchronize stream
    stream.synchronize()?;
    // measure kernel-only time via events
    let kernel_ms = stop_evt.elapsed_time_f32(&start_evt)? as f64;

    // copy back result
    d_mat.copy_to(mat_host)?;
    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

    Ok((total_ms, kernel_ms))
}

fn extract_solution(mat: &[f64], n: usize) -> Vec<f64> {
    let width = n + 1;
    (0..n).map(|i| mat[i * width + (width - 1)]).collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    // config
    let input = "slae.txt"; // file with augmented matrix
    let threads = 8usize;
    // load
    let (n, mat0) = load_augmented(input)?;
    println!("Loaded n = {}", n);

    // sequential
    let mut mat_seq = mat0.clone();
    let t0 = Instant::now();
    gauss_jordan_seq(&mut mat_seq, n).map_err(|e| format!("seq error: {}", e))?;
    let seq_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let sol_seq = extract_solution(&mat_seq, n);
    println!("Sequential time: {:.3} ms", seq_ms);

    // parallel (rayon)
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();
    let mut mat_par = mat0.clone();
    let t1 = Instant::now();
    gauss_jordan_parallel(&mut mat_par, n, threads).map_err(|e| format!("par error: {}", e))?;
    let par_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let sol_par = extract_solution(&mat_par, n);
    println!("Parallel ({} threads) time: {:.3} ms", threads, par_ms);

    // compare cpu seq vs par
    for i in 0..n {
        let a = sol_seq[i];
        let b = sol_par[i];
        if (a - b).abs() > 1e-6 {
            println!("Warning: CPU seq vs par mismatch at {}: {} vs {}", i, a, b);
            break;
        }
    }

    // gpu
    let mut mat_gpu = mat0.clone();
    // initialize CUDA only once (gauss_jordan_gpu does it internally)
    match gauss_jordan_gpu(&mut mat_gpu, n) {
        Ok((total_ms, kernel_ms)) => {
            let sol_gpu = extract_solution(&mat_gpu, n);
            println!("GPU total time (incl copies): {:.3} ms", total_ms);
            println!("GPU kernel-only time (events): {:.3} ms", kernel_ms);
            // compare
            for i in 0..n {
                let a = sol_seq[i];
                let b = sol_gpu[i];
                if (a - b).abs() > 1e-6 {
                    println!("Warning: CPU vs GPU mismatch at {}: {} vs {}", i, a, b);
                    break;
                }
            }
        }
        Err(e) => {
            eprintln!("GPU run error: {}", e);
        }
    }

    // optionally print solution (first few elements)
    println!("Solution (first min(10,n)): {:?}", &sol_seq[..std::cmp::min(10, n)]);

    Ok(())
}
