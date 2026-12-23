// Natural numbers of any size.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct Nat {
    limbs: Vec<u64>, // little endian, no leading zero limb; empty = 0
}

const KARATSUBA_THRESHOLD: usize = 64;
const SQR_KARATSUBA_THRESHOLD: usize = 128;
const DEC_BASE: u64 = 10_000_000_000_000_000_000; // 10^19 < 2^64
const DEC_CHUNK: usize = 19;

// ---- machine routines: rows of a product and sums with carry, written for these numbers ------------------------
// mulx/adcx/adox rows and add/sub with carry: 4.5 instructions per limb product, 3 per limb of add/sub.
use std::arch::global_asm;

global_asm!(
    r#"
// nat_mul_school(out: *mut u64, a: *const u64, na: usize, b: *const u64, nb: usize)
// Requires na >= 1, nb >= 2. Writes out[0..na+nb] = a*b (little-endian limbs).
// rdi=out, rsi=a, rdx=na, rcx=b, r8=nb
.globl nat_mul_school
.type nat_mul_school, @function
nat_mul_school:
    push %rbx
    push %rbp
    push %r12
    push %r13
    push %r14
    push %r15
    sub $24, %rsp
    mov %rdx, %r9          // r9 = na
    mov %rcx, %r15         // r15 = b base
    xor %r12d, %r12d       // r12 = 0
    xor %r13d, %r13d       // r13 = carry c = 0
    // ---- row 0 ----
    mov (%rsi), %rdx       // a[0]
    mulx (%r15), %rax, %r10 // rax=lo, r10=hi
    mov %rax, (%rdi)
    mov %r8, %rcx
    lea -1(%rcx), %rcx     // nb-1 iterations
    xor %r14d, %r14d       // CF=OF=0
    jrcxz .Lnat_row0_skip
    jmp .Lnat_row0_setup
.Lnat_row0_skip:
    jmp .Lnat_row0_end
.Lnat_row0_setup:
    lea 8(%r15), %rbp      // b+8
    lea 8(%rdi), %rbx      // out+8
.Lnat_row0_loop:
    mulx (%rbp), %rax, %r11
    adcx %r10, %rax
    mov %rax, (%rbx)
    adox %r12, %r11
    mov %r11, %r10
    lea 8(%rbp), %rbp
    lea 8(%rbx), %rbx
    lea -1(%rcx), %rcx
    jrcxz .Lnat_row0_loop_end
    jmp .Lnat_row0_loop
.Lnat_row0_loop_end:
.Lnat_row0_end:
    adcx %r12, %r10
    mov %r10, (%rdi,%r8,8)
    // ---- rows 1..na-1 ----
    lea -1(%r9), %rax
    mov %rax, 0(%rsp)      // remaining rows = na-1
    test %rax, %rax
    jz .Lnat_done
    lea 8(%rsi), %rsi      // a+8
    lea 8(%rdi), %rbx      // out+8 (row 1 start)
.Lnat_row_loop:
    mov (%rsi), %rdx       // a[i]
    // precompute m = nb-2, chunks4 = m>>2, rem = m&3
    mov %r8, %rcx
    sub $2, %rcx           // m
    mov %rcx, %r14
    and $3, %r14           // rem
    shr $2, %rcx           // chunks4
    xor %ebp, %ebp         // index = 0
    xor %eax, %eax         // CF=OF=0
    // j=0
    mulx (%r15), %rax, %r10
    adcx (%rbx), %rax
    mov %rax, (%rbx)
    adox 8(%rbx), %r10
    jrcxz .Lnat_mid_rem
.Lnat_mid_loop4:
    mulx 8(%r15,%rbp,8), %rax, %r11
    adcx %r10, %rax
    mov %rax, 8(%rbx,%rbp,8)
    adox 16(%rbx,%rbp,8), %r11
    mulx 16(%r15,%rbp,8), %rax, %r10
    adcx %r11, %rax
    mov %rax, 16(%rbx,%rbp,8)
    adox 24(%rbx,%rbp,8), %r10
    mulx 24(%r15,%rbp,8), %rax, %r11
    adcx %r10, %rax
    mov %rax, 24(%rbx,%rbp,8)
    adox 32(%rbx,%rbp,8), %r11
    mulx 32(%r15,%rbp,8), %rax, %r10
    adcx %r11, %rax
    mov %rax, 32(%rbx,%rbp,8)
    adox 40(%rbx,%rbp,8), %r10
    lea 4(%rbp), %rbp
    loop .Lnat_mid_loop4
.Lnat_mid_rem:
    mov %r14, %rcx
    jrcxz .Lnat_row_last
.Lnat_mid_rem_loop:
    mulx 8(%r15,%rbp,8), %rax, %r11
    adcx %r10, %rax
    mov %rax, 8(%rbx,%rbp,8)
    adox 16(%rbx,%rbp,8), %r11
    mov %r11, %r10
    lea 1(%rbp), %rbp
    lea -1(%rcx), %rcx
    jrcxz .Lnat_row_last
    jmp .Lnat_mid_rem_loop
.Lnat_row_last:
    lea -8(%r15,%r8,8), %rbp
    lea -8(%rbx,%r8,8), %r14
    mulx (%rbp), %rax, %r11
    adcx %r10, %rax
    mov %rax, (%r14)
    adox %r12, %r11        // r11 = hi + OF_prev (no overflow)
    adcx %r12, %r11        // r11 += CF
    adc %r13, %r11         // r11 += c + CF
    mov %r11, 8(%r14)      // out[i+nb]
    mov $0, %r13d
    adc $0, %r13           // c = carry out
    lea 8(%rsi), %rsi
    lea 8(%rbx), %rbx
    mov 0(%rsp), %rcx
    lea -1(%rcx), %rcx
    mov %rcx, 0(%rsp)
    jrcxz .Lnat_rows_done
    jmp .Lnat_row_loop
.Lnat_rows_done:
    jmp .Lnat_done
.Lnat_done:
    add $24, %rsp
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbp
    pop %rbx
    ret
.size nat_mul_school, .-nat_mul_school

// nat_mul_u64(out: *mut u64, a: *const u64, na: usize, b: u64)
.globl nat_mul_u64
.type nat_mul_u64, @function
nat_mul_u64:
    test %rdx, %rdx
    jz .Lnat_mu_done
    mov %rdx, %r10         // na
    mov %rcx, %rdx         // multiplier for mulx
    mov %r10, %rcx         // count = na
    xor %r8d, %r8d         // carry
    xor %r9d, %r9d         // zero
    xor %r11d, %r11d       // index
    xor %eax, %eax         // CF=OF=0
.Lnat_mu_loop:
    mulx (%rsi,%r11,8), %rax, %r10
    adcx %r8, %rax
    mov %rax, (%rdi,%r11,8)
    adox %r9, %r10
    mov %r10, %r8
    lea 1(%r11), %r11
    lea -1(%rcx), %rcx
    jrcxz .Lnat_mu_end
    jmp .Lnat_mu_loop
.Lnat_mu_end:
    adcx %r9, %r8
    mov %r8, (%rdi,%r11,8)
.Lnat_mu_done:
    ret
.size nat_mul_u64, .-nat_mul_u64

// nat_addmul_1(out: *mut u64, a: *const u64, n: usize, b: u64)
// out[0..n] += b*a[0..n]; out[n] must be 0 on entry; writes carry to out[n].
.globl nat_addmul_1
.type nat_addmul_1, @function
nat_addmul_1:
    push %rbx
    push %rbp
    push %r12
    push %r13
    push %r14
    push %r15
    mov %rdx, %r8          // n
    mov %rcx, %rdx         // multiplier
    xor %r12d, %r12d       // zero
    cmp $1, %r8
    je .Lnat_a1_one
    mov %r8, %rcx
    sub $2, %rcx           // m
    mov %rcx, %r14
    and $3, %r14           // rem
    shr $2, %rcx           // chunks4
    xor %ebp, %ebp         // index
    xor %eax, %eax         // CF=OF=0
    mulx (%rsi), %rax, %r11
    adcx (%rdi), %rax
    mov %rax, (%rdi)
    adox 8(%rdi), %r11
    jrcxz .Lnat_a1_rem
.Lnat_a1_loop4:
    mulx 8(%rsi,%rbp,8), %rax, %r10
    adcx %r11, %rax
    mov %rax, 8(%rdi,%rbp,8)
    adox 16(%rdi,%rbp,8), %r10
    mulx 16(%rsi,%rbp,8), %rax, %r11
    adcx %r10, %rax
    mov %rax, 16(%rdi,%rbp,8)
    adox 24(%rdi,%rbp,8), %r11
    mulx 24(%rsi,%rbp,8), %rax, %r10
    adcx %r11, %rax
    mov %rax, 24(%rdi,%rbp,8)
    adox 32(%rdi,%rbp,8), %r10
    mulx 32(%rsi,%rbp,8), %rax, %r11
    adcx %r10, %rax
    mov %rax, 32(%rdi,%rbp,8)
    adox 40(%rdi,%rbp,8), %r11
    lea 4(%rbp), %rbp
    loop .Lnat_a1_loop4
.Lnat_a1_rem:
    mov %r14, %rcx
    jrcxz .Lnat_a1_last
.Lnat_a1_rem_loop:
    mulx 8(%rsi,%rbp,8), %rax, %r10
    adcx %r11, %rax
    mov %rax, 8(%rdi,%rbp,8)
    adox 16(%rdi,%rbp,8), %r10
    mov %r10, %r11
    lea 1(%rbp), %rbp
    lea -1(%rcx), %rcx
    jrcxz .Lnat_a1_last
    jmp .Lnat_a1_rem_loop
.Lnat_a1_last:
    lea -8(%rsi,%r8,8), %rbp
    lea -8(%rdi,%r8,8), %r14
    mulx (%rbp), %rax, %r10
    adcx %r11, %rax
    mov %rax, (%r14)
    adox %r12, %r10
    adcx %r12, %r10
    mov %r10, 8(%r14)
    jmp .Lnat_a1_done
.Lnat_a1_one:
    xor %eax, %eax
    mulx (%rsi), %rax, %r11
    adcx (%rdi), %rax
    mov %rax, (%rdi)
    adox %r12, %r11
    adcx %r12, %r11
    mov %r11, 8(%rdi)
.Lnat_a1_done:
    pop %r15
    pop %r14
    pop %r13
    pop %r12
    pop %rbp
    pop %rbx
    ret
.size nat_addmul_1, .-nat_addmul_1

// nat_add_min(out: *mut u64, a: *const u64, b: *const u64, n: usize) -> carry
.globl nat_add_min
.type nat_add_min, @function
nat_add_min:
    mov %rcx, %r9
    shr $2, %r9
    mov %rcx, %r10
    and $3, %r10
    xor %r8d, %r8d
    clc
    mov %r9, %rcx
    jrcxz .Lnat_amin_tail
.Lnat_amin_loop4:
    mov (%rsi,%r8,8), %rax
    adc (%rdx,%r8,8), %rax
    mov %rax, (%rdi,%r8,8)
    mov 8(%rsi,%r8,8), %rax
    adc 8(%rdx,%r8,8), %rax
    mov %rax, 8(%rdi,%r8,8)
    mov 16(%rsi,%r8,8), %rax
    adc 16(%rdx,%r8,8), %rax
    mov %rax, 16(%rdi,%r8,8)
    mov 24(%rsi,%r8,8), %rax
    adc 24(%rdx,%r8,8), %rax
    mov %rax, 24(%rdi,%r8,8)
    lea 4(%r8), %r8
    loop .Lnat_amin_loop4
.Lnat_amin_tail:
    mov %r10, %rcx
    jrcxz .Lnat_amin_done
.Lnat_amin_tail_loop:
    mov (%rsi,%r8,8), %rax
    adc (%rdx,%r8,8), %rax
    mov %rax, (%rdi,%r8,8)
    lea 1(%r8), %r8
    lea -1(%rcx), %rcx
    jrcxz .Lnat_amin_done
    jmp .Lnat_amin_tail_loop
.Lnat_amin_done:
    setc %al
    movzbl %al, %eax
    ret
.size nat_add_min, .-nat_add_min

// nat_sub_min(out: *mut u64, a: *const u64, b: *const u64, n: usize) -> borrow
.globl nat_sub_min
.type nat_sub_min, @function
nat_sub_min:
    mov %rcx, %r9
    shr $2, %r9
    mov %rcx, %r10
    and $3, %r10
    xor %r8d, %r8d
    clc
    mov %r9, %rcx
    jrcxz .Lnat_smin_tail
.Lnat_smin_loop4:
    mov (%rsi,%r8,8), %rax
    sbb (%rdx,%r8,8), %rax
    mov %rax, (%rdi,%r8,8)
    mov 8(%rsi,%r8,8), %rax
    sbb 8(%rdx,%r8,8), %rax
    mov %rax, 8(%rdi,%r8,8)
    mov 16(%rsi,%r8,8), %rax
    sbb 16(%rdx,%r8,8), %rax
    mov %rax, 16(%rdi,%r8,8)
    mov 24(%rsi,%r8,8), %rax
    sbb 24(%rdx,%r8,8), %rax
    mov %rax, 24(%rdi,%r8,8)
    lea 4(%r8), %r8
    loop .Lnat_smin_loop4
.Lnat_smin_tail:
    mov %r10, %rcx
    jrcxz .Lnat_smin_done
.Lnat_smin_tail_loop:
    mov (%rsi,%r8,8), %rax
    sbb (%rdx,%r8,8), %rax
    mov %rax, (%rdi,%r8,8)
    lea 1(%r8), %r8
    lea -1(%rcx), %rcx
    jrcxz .Lnat_smin_done
    jmp .Lnat_smin_tail_loop
.Lnat_smin_done:
    setc %al
    movzbl %al, %eax
    ret
.size nat_sub_min, .-nat_sub_min
"#,
    options(att_syntax)
);

extern "C" {
    fn nat_mul_school(out: *mut u64, a: *const u64, na: usize, b: *const u64, nb: usize);
    fn nat_mul_u64(out: *mut u64, a: *const u64, na: usize, b: u64);
    fn nat_addmul_1(out: *mut u64, a: *const u64, n: usize, b: u64);
    fn nat_add_min(out: *mut u64, a: *const u64, b: *const u64, n: usize) -> u64;
    fn nat_sub_min(out: *mut u64, a: *const u64, b: *const u64, n: usize) -> u64;
}

#[inline]
fn trim(v: &mut Vec<u64>) {
    while let Some(&0) = v.last() {
        v.pop();
    }
}

#[target_feature(enable = "avx2")]
unsafe fn find_not_max(a: &[u64], start: usize, end: usize, out: *mut u64) -> usize {
    use std::arch::x86_64::*;
    let allones = _mm256_set1_epi64x(-1);
    let zero = _mm256_setzero_si256();
    let mut i = start;
    while i + 8 <= end {
        let v0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(a.as_ptr().add(i + 4) as *const __m256i);
        let x0 = _mm256_xor_si256(v0, allones);
        let x1 = _mm256_xor_si256(v1, allones);
        let t = _mm256_or_si256(x0, x1);
        if _mm256_testz_si256(t, t) != 0 {
            _mm256_storeu_si256(out.add(i) as *mut __m256i, zero);
            _mm256_storeu_si256(out.add(i + 4) as *mut __m256i, zero);
            i += 8;
        } else {
            break;
        }
    }
    while i + 4 <= end {
        let v0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let x0 = _mm256_xor_si256(v0, allones);
        if _mm256_testz_si256(x0, x0) != 0 {
            _mm256_storeu_si256(out.add(i) as *mut __m256i, zero);
            i += 4;
        } else {
            break;
        }
    }
    while i < end && a[i] == u64::MAX {
        *out.add(i) = 0;
        i += 1;
    }
    i
}

#[target_feature(enable = "avx2")]
unsafe fn find_not_zero(a: &[u64], start: usize, end: usize, out: *mut u64) -> usize {
    use std::arch::x86_64::*;
    let ones = _mm256_set1_epi64x(-1);
    let mut i = start;
    while i + 8 <= end {
        let v0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(a.as_ptr().add(i + 4) as *const __m256i);
        let t = _mm256_or_si256(v0, v1);
        if _mm256_testz_si256(t, t) != 0 {
            _mm256_storeu_si256(out.add(i) as *mut __m256i, ones);
            _mm256_storeu_si256(out.add(i + 4) as *mut __m256i, ones);
            i += 8;
        } else {
            break;
        }
    }
    while i + 4 <= end {
        let v0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        if _mm256_testz_si256(v0, v0) != 0 {
            _mm256_storeu_si256(out.add(i) as *mut __m256i, ones);
            i += 4;
        } else {
            break;
        }
    }
    while i < end && a[i] == 0 {
        *out.add(i) = u64::MAX;
        i += 1;
    }
    i
}

#[inline]
fn add_slices(a: &[u64], b: &[u64]) -> Vec<u64> {
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let nl = long.len();
    let ns = short.len();
    if ns == 0 {
        return long.to_vec();
    }
    let mut out: Vec<u64> = Vec::with_capacity(nl + 1);
    let carry = unsafe {
        let p = out.as_mut_ptr();
        let c = nat_add_min(p, long.as_ptr(), short.as_ptr(), ns);
        out.set_len(ns);
        c
    };
    if carry == 0 {
        out.extend_from_slice(&long[ns..nl]);
        return out;
    }
    let j = unsafe {
        let p = out.as_mut_ptr();
        let j = find_not_max(long, ns, nl, p);
        out.set_len(j);
        j
    };
    if j < nl {
        out.push(long[j] + 1);
        out.extend_from_slice(&long[j + 1..nl]);
    } else {
        out.push(1);
    }
    out
}

/// Requires a >= b (as limb slices, little endian).
#[inline]
fn sub_slices(a: &[u64], b: &[u64]) -> Vec<u64> {
    debug_assert!(cmp_slices(a, b) != std::cmp::Ordering::Less);
    let la = a.len();
    let lb = b.len();
    if lb == 0 {
        return a.to_vec();
    }
    let mut out: Vec<u64> = Vec::with_capacity(la);
    let borrow = unsafe {
        let p = out.as_mut_ptr();
        let c = nat_sub_min(p, a.as_ptr(), b.as_ptr(), lb);
        out.set_len(lb);
        c
    };
    if borrow == 0 {
        out.extend_from_slice(&a[lb..la]);
    } else {
        let j = unsafe {
            let p = out.as_mut_ptr();
            let j = find_not_zero(a, lb, la, p);
            out.set_len(j);
            j
        };
        if j < la {
            out.push(a[j] - 1);
            out.extend_from_slice(&a[j + 1..la]);
        }
    }
    trim(&mut out);
    out
}

#[inline]
fn cmp_slices(a: &[u64], b: &[u64]) -> std::cmp::Ordering {
    if a.len() != b.len() {
        return a.len().cmp(&b.len());
    }
    for i in (0..a.len()).rev() {
        if a[i] != b[i] {
            return a[i].cmp(&b[i]);
        }
    }
    std::cmp::Ordering::Equal
}

#[target_feature(enable = "avx2")]
unsafe fn count_nz_avx2(a: &[u64]) -> usize {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_si256();
    let mut cnt = 0usize;
    let mut i = 0usize;
    let n = a.len();
    while i + 8 <= n {
        let v0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let v1 = _mm256_loadu_si256(a.as_ptr().add(i + 4) as *const __m256i);
        let e0 = _mm256_cmpeq_epi64(v0, zero);
        let e1 = _mm256_cmpeq_epi64(v1, zero);
        let m0 = _mm256_movemask_pd(_mm256_castsi256_pd(e0)) as u32;
        let m1 = _mm256_movemask_pd(_mm256_castsi256_pd(e1)) as u32;
        cnt += 8 - (m0.count_ones() + m1.count_ones()) as usize;
        i += 8;
    }
    while i + 4 <= n {
        let v0 = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let e0 = _mm256_cmpeq_epi64(v0, zero);
        let m0 = _mm256_movemask_pd(_mm256_castsi256_pd(e0)) as u32;
        cnt += 4 - m0.count_ones() as usize;
        i += 4;
    }
    while i < n {
        if a[i] != 0 {
            cnt += 1;
        }
        i += 1;
    }
    cnt
}

/// Number of nonzero limbs, and if it is one, its position and value.
/// The slice is trimmed, so a single nonzero limb is the top one.
#[inline]
fn nz_info(a: &[u64]) -> (usize, Option<(usize, u64)>) {
    let cnt = unsafe { count_nz_avx2(a) };
    if cnt == 1 {
        let n = a.len();
        (1, Some((n - 1, a[n - 1])))
    } else {
        (cnt, None)
    }
}

fn is_pow2_slice(a: &[u64]) -> Option<usize> {
    if a.is_empty() {
        return None;
    }
    if a.len() == 1 {
        let v = a[0];
        return if v.is_power_of_two() { Some(v.trailing_zeros() as usize) } else { None };
    }
    let (cnt, single) = nz_info(a);
    if cnt != 1 {
        return None;
    }
    let (pos, v) = single.unwrap();
    if v.is_power_of_two() {
        Some(pos * 64 + v.trailing_zeros() as usize)
    } else {
        None
    }
}

fn pow2_slices(bitpos: usize) -> Vec<u64> {
    let word = bitpos / 64;
    let bit = bitpos % 64;
    let mut out = vec![0u64; word + 1];
    out[word] = 1u64 << bit;
    out
}

fn shl_slices(a: &[u64], n: u64) -> Vec<u64> {
    if a.is_empty() || n == 0 {
        return a.to_vec();
    }
    let word = (n / 64) as usize;
    let bit = (n % 64) as u32;
    let na = a.len();
    let total = na + word + if bit > 0 { 1 } else { 0 };
    let mut out: Vec<u64> = Vec::with_capacity(total);
    unsafe {
        let p = out.as_mut_ptr();
        if word > 0 {
            std::ptr::write_bytes(p, 0, word);
        }
        if bit == 0 {
            std::ptr::copy_nonoverlapping(a.as_ptr(), p.add(word), na);
            out.set_len(word + na);
        } else {
            let mut carry = 0u64;
            for i in 0..na {
                let x = a[i];
                *p.add(word + i) = (x << bit) | carry;
                carry = x >> (64 - bit);
            }
            *p.add(word + na) = carry;
            out.set_len(word + na + 1);
        }
    }
    trim(&mut out);
    out
}

fn shr_slices(a: &[u64], n: u64) -> Vec<u64> {
    if a.is_empty() || n == 0 {
        return a.to_vec();
    }
    let word = (n / 64) as usize;
    if word >= a.len() {
        return Vec::new();
    }
    let bit = (n % 64) as u32;
    let new_len = a.len() - word;
    let mut out = vec![0u64; new_len];
    if bit == 0 {
        out.copy_from_slice(&a[word..]);
    } else {
        let lshift = 64 - bit;
        for i in 0..new_len - 1 {
            out[i] = (a[word + i] >> bit) | (a[word + i + 1] << lshift);
        }
        out[new_len - 1] = a[a.len() - 1] >> bit;
    }
    trim(&mut out);
    out
}

fn mask_low_bits(a: &[u64], bits: usize) -> Vec<u64> {
    if a.is_empty() || bits == 0 {
        return Vec::new();
    }
    let full = bits / 64;
    if full >= a.len() {
        return a.to_vec();
    }
    let rem = bits % 64;
    if rem == 0 {
        let mut out = a[..full].to_vec();
        trim(&mut out);
        return out;
    }
    let mut out = vec![0u64; full + 1];
    out[..full].copy_from_slice(&a[..full]);
    out[full] = a[full] & ((1u64 << rem) - 1);
    trim(&mut out);
    out
}

fn sparse_pair_mul(a: &[u64], nza: usize, b: &[u64], nzb: usize) -> Vec<u64> {
    let la = a.len();
    let lb = b.len();
    let mut out = vec![0u64; la + lb];
    let mut an: Vec<(usize, u64)> = Vec::with_capacity(nza);
    for (i, &v) in a.iter().enumerate() {
        if v != 0 {
            an.push((i, v));
        }
    }
    let mut bn: Vec<(usize, u64)> = Vec::with_capacity(nzb);
    for (j, &w) in b.iter().enumerate() {
        if w != 0 {
            bn.push((j, w));
        }
    }
    for &(i, v) in &an {
        for &(j, w) in &bn {
            let k = i + j;
            let p = (v as u128) * (w as u128);
            let lo = p as u64;
            let hi = (p >> 64) as u64;
            let (s, c1) = out[k].overflowing_add(lo);
            out[k] = s;
            let (s2, c2) = out[k + 1].overflowing_add(hi);
            let (s3, c3) = s2.overflowing_add(c1 as u64);
            out[k + 1] = s3;
            let mut carry = (c2 as u64) + (c3 as u64);
            let mut idx = k + 2;
            while carry != 0 {
                let (s, c) = out[idx].overflowing_add(carry);
                out[idx] = s;
                carry = c as u64;
                idx += 1;
            }
        }
    }
    trim(&mut out);
    out
}

#[inline]
fn add_at(res: &mut [u64], x: &[u64], off: usize) {
    let mut carry: u128 = 0;
    let mut i = 0;
    while i < x.len() {
        let t = res[off + i] as u128 + x[i] as u128 + carry;
        res[off + i] = t as u64;
        carry = t >> 64;
        i += 1;
    }
    let mut k = off + x.len();
    while carry != 0 {
        let t = res[k] as u128 + carry;
        res[k] = t as u64;
        carry = t >> 64;
        k += 1;
    }
}

fn mul_school_dispatch(a: &[u64], b: &[u64]) -> Vec<u64> {
    let na = a.len();
    let nb = b.len();
    if na == 0 || nb == 0 {
        return Vec::new();
    }
    if na == 1 {
        let mut out = vec![0u64; nb + 1];
        unsafe { nat_mul_u64(out.as_mut_ptr(), b.as_ptr(), nb, a[0]) };
        trim(&mut out);
        return out;
    }
    if nb == 1 {
        let mut out = vec![0u64; na + 1];
        unsafe { nat_mul_u64(out.as_mut_ptr(), a.as_ptr(), na, b[0]) };
        trim(&mut out);
        return out;
    }
    let mut out = vec![0u64; na + nb];
    if na <= nb {
        unsafe { nat_mul_school(out.as_mut_ptr(), a.as_ptr(), na, b.as_ptr(), nb) };
    } else {
        unsafe { nat_mul_school(out.as_mut_ptr(), b.as_ptr(), nb, a.as_ptr(), na) };
    }
    trim(&mut out);
    out
}

fn mul_kara(a: &[u64], b: &[u64]) -> Vec<u64> {
    let na = a.len();
    let nb = b.len();
    if na == 0 || nb == 0 {
        return Vec::new();
    }
    if na == 1 || nb == 1 || na.min(nb) <= KARATSUBA_THRESHOLD {
        return mul_school_dispatch(a, b);
    }
    if na > nb {
        return mul_kara(b, a);
    }
    if nb > 2 * na {
        let mut out = vec![0u64; na + nb];
        let mut pos = 0usize;
        while pos < nb {
            let clen = (nb - pos).min(na);
            let chunk = &b[pos..pos + clen];
            let p = mul_kara(a, chunk);
            add_at(&mut out, &p, pos);
            pos += clen;
        }
        trim(&mut out);
        return out;
    }
    let k = na / 2;
    let a0 = &a[..k];
    let a1 = &a[k..];
    let b0 = &b[..k];
    let b1 = &b[k..];
    let z0 = mul_kara(a0, b0);
    let z2 = mul_kara(a1, b1);
    let s1 = add_slices(a0, a1);
    let s2 = add_slices(b0, b1);
    let mut z1 = mul_kara(&s1, &s2);
    z1 = sub_slices(&z1, &z0);
    z1 = sub_slices(&z1, &z2);
    let mut out = vec![0u64; na + nb];
    add_at(&mut out, &z0, 0);
    add_at(&mut out, &z1, k);
    add_at(&mut out, &z2, 2 * k);
    trim(&mut out);
    out
}

fn mul_limbs(a: &[u64], b: &[u64]) -> Vec<u64> {
    let la = a.len();
    let lb = b.len();
    if la == 0 || lb == 0 {
        return Vec::new();
    }
    let (nza, single_a) = nz_info(a);
    let (nzb, single_b) = nz_info(b);
    if nza == 0 || nzb == 0 {
        return Vec::new();
    }
    if nza == 1 || nzb == 1 {
        let (single, other, nz_other, lc) =
            if nza == 1 { (single_a.unwrap(), b, nzb, lb) } else { (single_b.unwrap(), a, nza, la) };
        let (p, v) = single;
        if nz_other > 1 && nz_other * 8 < lc {
            return sparse_pair_mul(a, nza, b, nzb);
        }
        if v.is_power_of_two() {
            let k = v.trailing_zeros() as usize;
            return shl_slices(other, p as u64 * 64 + k as u64);
        }
        let mut out = vec![0u64; p + lc + 1];
        unsafe { nat_mul_u64(out.as_mut_ptr().add(p), other.as_ptr(), lc, v) };
        trim(&mut out);
        return out;
    }
    let cost_a = (nza as u64) * (lb as u64);
    let cost_b = (nzb as u64) * (la as u64);
    let cost_row = cost_a.min(cost_b);
    let cost_pair = (nza as u64) * (nzb as u64);
    if cost_pair * 2 < cost_row {
        return sparse_pair_mul(a, nza, b, nzb);
    }
    let (row, row_nz, other) = if cost_a <= cost_b { (a, nza, b) } else { (b, nzb, a) };
    if row_nz < row.len() {
        let mut out = vec![0u64; la + lb];
        for (i, &v) in row.iter().enumerate() {
            if v != 0 {
                unsafe { nat_addmul_1(out.as_mut_ptr().add(i), other.as_ptr(), other.len(), v) };
            }
        }
        trim(&mut out);
        return out;
    }
    let min_len = la.min(lb);
    let dense_enough = nza * 2 >= la && nzb * 2 >= lb;
    if dense_enough && la == lb && la > KARATSUBA_THRESHOLD && a == b {
        return sqr_slices(a);
    }
    if dense_enough && min_len > KARATSUBA_THRESHOLD {
        return mul_kara(a, b);
    }
    mul_school_dispatch(a, b)
}

fn sqr_school(a: &[u64]) -> Vec<u64> {
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0u64; 2 * n];
    for i in 0..n - 1 {
        let v = a[i];
        if v != 0 {
            let m = n - 1 - i;
            unsafe { nat_addmul_1(out.as_mut_ptr().add(2 * i + 1), a.as_ptr().add(i + 1), m, v) };
        }
    }
    let mut carry = 0u64;
    for k in 0..2 * n {
        let v = out[k];
        out[k] = (v << 1) | carry;
        carry = v >> 63;
    }
    for i in 0..n {
        let v = a[i];
        if v != 0 {
            let p = (v as u128) * (v as u128);
            let lo = p as u64;
            let hi = (p >> 64) as u64;
            let k = 2 * i;
            let (s, c1) = out[k].overflowing_add(lo);
            out[k] = s;
            let (s2, c2) = out[k + 1].overflowing_add(hi);
            let (s3, c3) = s2.overflowing_add(c1 as u64);
            out[k + 1] = s3;
            let mut carry = (c2 as u64) + (c3 as u64);
            let mut idx = k + 2;
            while carry != 0 {
                let (s, c) = out[idx].overflowing_add(carry);
                out[idx] = s;
                carry = c as u64;
                idx += 1;
            }
        }
    }
    trim(&mut out);
    out
}

fn sqr_karatsuba(a: &[u64]) -> Vec<u64> {
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    if n <= SQR_KARATSUBA_THRESHOLD {
        return sqr_school(a);
    }
    let k = n / 2;
    let a0 = &a[..k];
    let a1 = &a[k..];
    let z0 = sqr_karatsuba(a0);
    let z2 = sqr_karatsuba(a1);
    let s = add_slices(a0, a1);
    let mut z1 = sqr_karatsuba(&s);
    z1 = sub_slices(&z1, &z0);
    z1 = sub_slices(&z1, &z2);
    let mut out = vec![0u64; 2 * n];
    add_at(&mut out, &z0, 0);
    add_at(&mut out, &z1, k);
    add_at(&mut out, &z2, 2 * k);
    trim(&mut out);
    out
}

fn sqr_sparse(a: &[u64]) -> Vec<u64> {
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    let mut out = vec![0u64; 2 * n];
    let mut nz: Vec<(usize, u64)> = Vec::new();
    for (i, &v) in a.iter().enumerate() {
        if v != 0 {
            nz.push((i, v));
        }
    }
    for x in 0..nz.len() {
        let (i, v) = nz[x];
        for y in x + 1..nz.len() {
            let (j, w) = nz[y];
            let k = i + j;
            let p = (v as u128) * (w as u128);
            let lo = p as u64;
            let hi = (p >> 64) as u64;
            let (s, c1) = out[k].overflowing_add(lo);
            out[k] = s;
            let (s2, c2) = out[k + 1].overflowing_add(hi);
            let (s3, c3) = s2.overflowing_add(c1 as u64);
            out[k + 1] = s3;
            let mut carry = (c2 as u64) + (c3 as u64);
            let mut idx = k + 2;
            while carry != 0 {
                let (s, c) = out[idx].overflowing_add(carry);
                out[idx] = s;
                carry = c as u64;
                idx += 1;
            }
        }
    }
    let mut carry = 0u64;
    for k in 0..2 * n {
        let v = out[k];
        out[k] = (v << 1) | carry;
        carry = v >> 63;
    }
    for &(i, v) in &nz {
        let p = (v as u128) * (v as u128);
        let lo = p as u64;
        let hi = (p >> 64) as u64;
        let k = 2 * i;
        let (s, c1) = out[k].overflowing_add(lo);
        out[k] = s;
        let (s2, c2) = out[k + 1].overflowing_add(hi);
        let (s3, c3) = s2.overflowing_add(c1 as u64);
        out[k + 1] = s3;
        let mut carry = (c2 as u64) + (c3 as u64);
        let mut idx = k + 2;
        while carry != 0 {
            let (s, c) = out[idx].overflowing_add(carry);
            out[idx] = s;
            carry = c as u64;
            idx += 1;
        }
    }
    trim(&mut out);
    out
}

fn sqr_slices(a: &[u64]) -> Vec<u64> {
    let n = a.len();
    if n == 0 {
        return Vec::new();
    }
    let (nz, single) = nz_info(a);
    if nz == 1 {
        let (pos, v) = single.unwrap();
        if v.is_power_of_two() {
            let k = pos * 64 + v.trailing_zeros() as usize;
            return pow2_slices(2 * k);
        }
        let p = (v as u128) * (v as u128);
        let lo = p as u64;
        let hi = (p >> 64) as u64;
        let mut out = vec![0u64; 2 * n];
        out[2 * pos] = lo;
        out[2 * pos + 1] = hi;
        trim(&mut out);
        return out;
    }
    let dense_est = if n <= SQR_KARATSUBA_THRESHOLD {
        (n as u64) * ((n + 1) as u64) / 2 * 5
    } else {
        let mut x = n as u64;
        let mut c = 0u64;
        while x > SQR_KARATSUBA_THRESHOLD as u64 {
            x = (x + 1) / 2;
            c += 1;
        }
        let mut p = 1u64;
        for _ in 0..c {
            p *= 3;
        }
        p * (x * (x + 1) / 2) * 5 + (n as u64) * 20 * c
    };
    let sparse_est = (nz as u64) * ((nz + 1) as u64) / 2 * 8 + (n as u64) * 8;
    if sparse_est < dense_est {
        return sqr_sparse(a);
    }
    if n <= SQR_KARATSUBA_THRESHOLD {
        sqr_school(a)
    } else {
        sqr_karatsuba(a)
    }
}

fn pow_slices(a: &[u64], exp: u32) -> Vec<u64> {
    if exp == 0 {
        return vec![1];
    }
    if a.is_empty() {
        return Vec::new();
    }
    let (nz, single) = nz_info(a);
    if nz == 1 {
        let (pos, v) = single.unwrap();
        if v.is_power_of_two() {
            let k = pos * 64 + v.trailing_zeros() as usize;
            if let Some(shift) = k.checked_mul(exp as usize) {
                return pow2_slices(shift);
            }
        } else if let Some(word_shift) = pos.checked_mul(exp as usize) {
            if exp == 2 {
                let p = (v as u128) * (v as u128);
                let lo = p as u64;
                let hi = (p >> 64) as u64;
                let mut out = vec![0u64; word_shift + if hi != 0 { 2 } else { 1 }];
                out[word_shift] = lo;
                if hi != 0 {
                    out[word_shift + 1] = hi;
                }
                trim(&mut out);
                return out;
            }
            if exp == 5 {
                let v128 = v as u128;
                if let Some(v2) = v128.checked_mul(v128) {
                    if let Some(v4) = v2.checked_mul(v2) {
                        if let Some(v5) = v4.checked_mul(v128) {
                            let lo = v5 as u64;
                            let hi = (v5 >> 64) as u64;
                            let mut out = vec![0u64; word_shift + if hi != 0 { 2 } else { 1 }];
                            out[word_shift] = lo;
                            if hi != 0 {
                                out[word_shift + 1] = hi;
                            }
                            trim(&mut out);
                            return out;
                        }
                    }
                }
            }
            let mut res: Vec<u64> = vec![1];
            let mut base: Vec<u64> = vec![v];
            let mut e = exp;
            while e > 0 {
                if e & 1 == 1 {
                    res = mul_limbs(&res, &base);
                }
                e >>= 1;
                if e > 0 {
                    base = sqr_slices(&base);
                }
            }
            if word_shift == 0 {
                return res;
            }
            let mut out = vec![0u64; word_shift + res.len()];
            out[word_shift..].copy_from_slice(&res);
            return out;
        }
    }
    if exp == 2 {
        return sqr_slices(a);
    }
    let mut res: Vec<u64> = vec![1];
    let mut base = a.to_vec();
    let mut e = exp;
    while e > 0 {
        if e & 1 == 1 {
            res = mul_limbs(&res, &base);
        }
        e >>= 1;
        if e > 0 {
            base = sqr_slices(&base);
        }
    }
    res
}

fn div_mod_small(limbs: &[u64], d: u64) -> (Vec<u64>, u64) {
    let d = d as u128;
    let mut q = vec![0u64; limbs.len()];
    let mut rem: u128 = 0;
    for i in (0..limbs.len()).rev() {
        let cur = (rem << 64) | limbs[i] as u128;
        q[i] = (cur / d) as u64;
        rem = cur % d;
    }
    trim(&mut q);
    (q, rem as u64)
}

#[inline]
fn to_u128(limbs: &[u64]) -> u128 {
    match limbs.len() {
        0 => 0,
        1 => limbs[0] as u128,
        2 => (limbs[1] as u128) << 64 | limbs[0] as u128,
        _ => unreachable!(),
    }
}

#[inline]
fn from_u128(x: u128) -> Nat {
    if x == 0 {
        Nat { limbs: Vec::new() }
    } else if x >> 64 == 0 {
        Nat { limbs: vec![x as u64] }
    } else {
        Nat { limbs: vec![x as u64, (x >> 64) as u64] }
    }
}

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn mul_signed(x: &[u64], c: i128) -> (bool, Vec<u64>) {
    if c == 0 || x.is_empty() {
        return (false, Vec::new());
    }
    let neg = c < 0;
    let mag = c.unsigned_abs();
    let mut out = Vec::with_capacity(x.len() + 2);
    let mut carry: u128 = 0;
    for &xi in x {
        let t = xi as u128 * mag + carry;
        out.push(t as u64);
        carry = t >> 64;
    }
    while carry != 0 {
        out.push(carry as u64);
        carry >>= 64;
    }
    trim(&mut out);
    (neg, out)
}

fn add_signed(a: (bool, Vec<u64>), b: (bool, Vec<u64>)) -> (bool, Vec<u64>) {
    let (na, va) = a;
    let (nb, vb) = b;
    if na == nb {
        return (na, add_slices(&va, &vb));
    }
    match cmp_slices(&va, &vb) {
        std::cmp::Ordering::Equal => (false, Vec::new()),
        std::cmp::Ordering::Greater => (na, sub_slices(&va, &vb)),
        std::cmp::Ordering::Less => (nb, sub_slices(&vb, &va)),
    }
}

/// A * x + B * y, known to be non-negative.
fn lincomb(x: &Nat, cx: i128, y: &Nat, cy: i128) -> Nat {
    let (neg, limbs) = add_signed(mul_signed(&x.limbs, cx), mul_signed(&y.limbs, cy));
    assert!(!neg || limbs.is_empty());
    Nat { limbs }
}

fn pow10_powers() -> Vec<Nat> {
    vec![Nat::from_u64(DEC_BASE)]
}

fn ensure_pow10(powers: &mut Vec<Nat>, k: usize) {
    while powers.len() <= k {
        let last = powers.last().unwrap().clone();
        let next = last.mul(&last);
        powers.push(next);
    }
}

fn parse_digits(b: &[u8]) -> Nat {
    // b is non-empty and all ASCII digits; leading zeros allowed.
    let mut i = 0;
    while i + 1 < b.len() && b[i] == b'0' {
        i += 1;
    }
    let b = &b[i..];
    if b.len() <= DEC_CHUNK {
        let mut v: u64 = 0;
        for &c in b {
            v = v * 10 + (c - b'0') as u64;
        }
        return Nat::from_u64(v);
    }
    // Largest k with 19 * 2^k < b.len().
    let mut k = 0usize;
    while DEC_CHUNK * (1usize << (k + 1)) < b.len() {
        k += 1;
    }
    let low_len = DEC_CHUNK * (1usize << k);
    let split = b.len() - low_len;
    let high = parse_digits(&b[..split]);
    let low = parse_digits(&b[split..]);
    let mut powers = pow10_powers();
    ensure_pow10(&mut powers, k);
    high.mul(&powers[k]).add(&low)
}

fn to_dec_rec(n: &Nat, powers: &mut Vec<Nat>) -> String {
    if n.limbs.len() <= 2 {
        return to_u128(&n.limbs).to_string();
    }
    // Find largest k with powers[k] <= n.
    let mut k = 0usize;
    loop {
        ensure_pow10(powers, k);
        if powers[k].cmp(n) == std::cmp::Ordering::Greater {
            break;
        }
        k += 1;
    }
    if k == 0 {
        return to_u128(&n.limbs).to_string();
    }
    let k = k - 1;
    let (q, r) = n.div_mod(&powers[k]);
    let mut out = to_dec_rec(&q, powers);
    let low = to_dec_rec(&r, powers);
    let width = DEC_CHUNK * (1usize << k);
    for _ in low.len()..width {
        out.push('0');
    }
    out.push_str(&low);
    out
}

impl Nat {
    /// Visit every limb. Explicit blocks avoid a branch per word in cold-profile builds.
    #[inline(never)]
    pub(crate) fn literal_digest(&self) -> u64 {
        use std::arch::x86_64::_mm_crc32_u64;
        let mut h = self.limbs.len() as u64;
        let mut blocks = self.limbs.chunks_exact(16);
        // SSE4.2 is part of the checker's x86-64-v3 target.
        unsafe {
            for b in &mut blocks {
                macro_rules! fold {
                    ($($i:literal),*) => { $(h = _mm_crc32_u64(h, b[$i]);)* };
                }
                fold!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
            }
            for &x in blocks.remainder() {
                h = _mm_crc32_u64(h, x);
            }
        }
        h
    }

    pub fn limb_count(&self) -> usize {
        self.limbs.len()
    }
    /// A fast hash for the literal table. It only finds candidates: equality is always compared limb by limb.
    pub fn fast_hash(&self) -> u64 {
        let mut h = self.limbs.len() as u64;
        for &x in &self.limbs {
            h = (h.rotate_left(5) ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        h ^ (h >> 32)
    }
    pub fn from_u64(x: u64) -> Nat {
        if x == 0 {
            Nat { limbs: Vec::new() }
        } else {
            Nat { limbs: vec![x] }
        }
    }
    pub fn to_u64(&self) -> Option<u64> {
        match self.limbs.len() {
            0 => Some(0),
            1 => Some(self.limbs[0]),
            _ => None,
        }
    }
    pub fn is_zero(&self) -> bool {
        self.limbs.is_empty()
    }
    pub fn bits(&self) -> u64 {
        match self.limbs.last() {
            None => 0,
            Some(&top) => (self.limbs.len() as u64 - 1) * 64 + (64 - top.leading_zeros() as u64),
        }
    }
    /// One or more digits, nothing else (a leading zero only for "0" itself).
    pub fn from_decimal(s: &str) -> Option<Nat> {
        let b = s.as_bytes();
        if b.is_empty() {
            return None;
        }
        if !b.iter().all(|c| c.is_ascii_digit()) {
            return None;
        }
        if b.len() > 1 && b[0] == b'0' {
            return None;
        }
        if b == b"0" {
            return Some(Nat { limbs: Vec::new() });
        }
        Some(parse_digits(b))
    }
    pub fn to_decimal(&self) -> String {
        if self.limbs.is_empty() {
            return "0".to_string();
        }
        let mut powers = pow10_powers();
        to_dec_rec(self, &mut powers)
    }
    pub fn cmp(&self, o: &Nat) -> std::cmp::Ordering {
        cmp_slices(&self.limbs, &o.limbs)
    }
    pub fn add(&self, o: &Nat) -> Nat {
        Nat { limbs: add_slices(&self.limbs, &o.limbs) }
    }
    /// 0 when `o` is larger.
    pub fn sub(&self, o: &Nat) -> Nat {
        if cmp_slices(&self.limbs, &o.limbs) == std::cmp::Ordering::Less {
            return Nat { limbs: Vec::new() };
        }
        Nat { limbs: sub_slices(&self.limbs, &o.limbs) }
    }
    pub fn mul(&self, o: &Nat) -> Nat {
        Nat { limbs: mul_limbs(&self.limbs, &o.limbs) }
    }
    /// `x / 0 = 0`, `x % 0 = x`.
    pub fn div_mod(&self, o: &Nat) -> (Nat, Nat) {
        if o.limbs.is_empty() {
            return (Nat::from_u64(0), self.clone());
        }
        match cmp_slices(&self.limbs, &o.limbs) {
            std::cmp::Ordering::Less => return (Nat::from_u64(0), self.clone()),
            std::cmp::Ordering::Equal => return (Nat::from_u64(1), Nat::from_u64(0)),
            std::cmp::Ordering::Greater => {}
        }
        if let Some(shift) = is_pow2_slice(&o.limbs) {
            let q = shr_slices(&self.limbs, shift as u64);
            let r = mask_low_bits(&self.limbs, shift);
            return (Nat { limbs: q }, Nat { limbs: r });
        }
        if o.limbs.len() == 1 {
            let (q, r) = div_mod_small(&self.limbs, o.limbs[0]);
            return (Nat { limbs: q }, Nat::from_u64(r));
        }
        // Knuth, TAOCP vol. 2, Algorithm D.
        let n = o.limbs.len();
        let m = self.limbs.len() - n;
        let shift = o.limbs[n - 1].leading_zeros();
        // Normalize v so its top bit is set.
        let vn: Vec<u64> = if shift == 0 {
            o.limbs.clone()
        } else {
            let mut v = vec![0u64; n];
            let mut carry = 0u64;
            for i in 0..n {
                v[i] = (o.limbs[i] << shift) | carry;
                carry = o.limbs[i] >> (64 - shift);
            }
            v
        };
        // Normalize u; one extra limb on top.
        let mut un = vec![0u64; self.limbs.len() + 1];
        if shift == 0 {
            un[..self.limbs.len()].copy_from_slice(&self.limbs);
        } else {
            let mut carry = 0u64;
            for i in 0..self.limbs.len() {
                un[i] = (self.limbs[i] << shift) | carry;
                carry = self.limbs[i] >> (64 - shift);
            }
            un[self.limbs.len()] = carry;
        }
        let mut q = vec![0u64; m + 1];
        let vtop = vn[n - 1] as u128;
        let vnext = vn[n - 2] as u128;
        let base: u128 = 1u128 << 64;
        for j in (0..=m).rev() {
            let num = ((un[j + n] as u128) << 64) | un[j + n - 1] as u128;
            let mut qhat = num / vtop;
            let mut rhat = num % vtop;
            if qhat >= base {
                qhat = base - 1;
                rhat = num - qhat * vtop;
            }
            while rhat < base && qhat * vnext > rhat * base + un[j + n - 2] as u128 {
                qhat -= 1;
                rhat += vtop;
            }
            // Multiply and subtract qhat * vn from un[j..=j+n].
            let mut borrow: u128 = 0;
            for i in 0..n {
                let p = qhat * vn[i] as u128 + borrow;
                let lo = (p as u64) as u128;
                let hi = p >> 64;
                let ui = un[j + i] as u128;
                if ui >= lo {
                    un[j + i] = (ui - lo) as u64;
                    borrow = hi;
                } else {
                    un[j + i] = (ui + base - lo) as u64;
                    borrow = hi + 1;
                }
            }
            let top = un[j + n] as u128;
            if top >= borrow {
                un[j + n] = (top - borrow) as u64;
                q[j] = qhat as u64;
            } else {
                // Add back one multiple of vn.
                qhat -= 1;
                let mut carry: u128 = 0;
                for i in 0..n {
                    let t = un[j + i] as u128 + vn[i] as u128 + carry;
                    un[j + i] = t as u64;
                    carry = t >> 64;
                }
                let t = top + base - borrow + carry;
                un[j + n] = t as u64;
                q[j] = qhat as u64;
            }
        }
        trim(&mut q);
        // Remainder is un[0..n] shifted right by `shift`.
        let mut r = vec![0u64; n];
        if shift == 0 {
            r.copy_from_slice(&un[..n]);
        } else {
            for i in 0..n {
                let lo = un[i] >> shift;
                let hi = if i + 1 < n { un[i + 1] << (64 - shift) } else { 0 };
                r[i] = lo | hi;
            }
        }
        trim(&mut r);
        (Nat { limbs: q }, Nat { limbs: r })
    }
    pub fn gcd(&self, o: &Nat) -> Nat {
        if let (Some(a), Some(b)) = (self.to_u64(), o.to_u64()) {
            let (mut a, mut b) = (a, b);
            while b != 0 {
                let t = a % b;
                a = b;
                b = t;
            }
            return Nat::from_u64(a);
        }
        let mut a = self.clone();
        let mut b = o.clone();
        if a.cmp(&b) == std::cmp::Ordering::Less {
            std::mem::swap(&mut a, &mut b);
        }
        loop {
            if b.is_zero() {
                return a;
            }
            if a.limbs.len() <= 2 {
                return from_u128(gcd_u128(to_u128(&a.limbs), to_u128(&b.limbs)));
            }
            if b.limbs.len() <= 1 {
                let d = b.limbs[0];
                let (_, r) = div_mod_small(&a.limbs, d);
                let mut x = r;
                let mut y = d;
                while y != 0 {
                    let t = x % y;
                    x = y;
                    y = t;
                }
                return Nat::from_u64(x);
            }
            // Lehmer step on the top 128 bits.
            let ba = a.bits();
            let bb = b.bits();
            let k = ba - 128;
            if bb <= k {
                let (_, r) = a.div_mod(&b);
                a = b;
                b = r;
                continue;
            }
            let x = to_u128(&a.shr(k).limbs);
            let y = to_u128(&b.shr(k).limbs);
            let mut r0 = x;
            let mut r1 = y;
            let mut a00: i128 = 1;
            let mut a01: i128 = 0;
            let mut a10: i128 = 0;
            let mut a11: i128 = 1;
            let cap: i128 = 1 << 62;
            loop {
                if r1 == 0 {
                    break;
                }
                let q = r0 / r1;
                if q == 0 || q > cap as u128 {
                    break;
                }
                let q = q as i128;
                let na00 = a00 - q * a10;
                let na01 = a01 - q * a11;
                let s_new = na00.unsigned_abs() + na01.unsigned_abs();
                let s_cur = a10.unsigned_abs() + a11.unsigned_abs();
                if s_new > cap as u128 {
                    break;
                }
                let r_new = r0 - q as u128 * r1;
                // Exactness condition: |A'|+|B'| <= r_new and
                // r_new + |A'|+|B'| + |C|+|D| < r1.
                if s_new > r_new {
                    break;
                }
                let need = s_new + s_cur;
                if r1 <= need || r_new >= r1 - need {
                    break;
                }
                r0 = r1;
                r1 = r_new;
                a00 = a10;
                a01 = a11;
                a10 = na00;
                a11 = na01;
            }
            if a00 == 1 && a01 == 0 && a10 == 0 && a11 == 1 {
                let (_, r) = a.div_mod(&b);
                a = b;
                b = r;
                continue;
            }
            let new_a = lincomb(&a, a00, &b, a01);
            let new_b = lincomb(&a, a10, &b, a11);
            if new_a.cmp(&new_b) == std::cmp::Ordering::Less {
                a = new_b;
                b = new_a;
            } else {
                a = new_a;
                b = new_b;
            }
        }
    }
    /// Lean admits a 32-bit exponent. For bases zero and one the result
    /// stays bounded even beyond our general exponent budget.
    pub fn kernel_pow(&self, exponent: &Nat) -> Option<Nat> {
        let e = u32::try_from(exponent.to_u64()?).ok()?;
        if e == 0 {
            return Some(Nat::from_u64(1));
        }
        if self.bits() <= 1 {
            return Some(self.clone());
        }
        (e <= 1 << 24).then(|| self.pow(e))
    }

    pub fn pow(&self, e: u32) -> Nat {
        Nat { limbs: pow_slices(&self.limbs, e) }
    }
    pub fn shl(&self, n: u64) -> Nat {
        Nat { limbs: shl_slices(&self.limbs, n) }
    }
    pub fn shr(&self, n: u64) -> Nat {
        Nat { limbs: shr_slices(&self.limbs, n) }
    }
    pub fn and(&self, o: &Nat) -> Nat {
        let n = self.limbs.len().min(o.limbs.len());
        let mut out: Vec<u64> = (0..n).map(|i| self.limbs[i] & o.limbs[i]).collect();
        trim(&mut out);
        Nat { limbs: out }
    }
    pub fn or(&self, o: &Nat) -> Nat {
        let (long, short) =
            if self.limbs.len() >= o.limbs.len() { (&self.limbs, &o.limbs) } else { (&o.limbs, &self.limbs) };
        if long.is_empty() {
            return Nat { limbs: Vec::new() };
        }
        let mut out = long.clone();
        // Use the common prefix only. The remainder of the longer operand is unchanged.
        let mut i = 0;
        while short.len() - i >= 4 {
            use std::arch::x86_64::*;
            // Both slices contain the next four limbs. No alignment is assumed.
            unsafe {
                let p = out.as_mut_ptr().add(i).cast::<__m256i>();
                let x = _mm256_loadu_si256(p);
                let y = _mm256_loadu_si256(short.as_ptr().add(i).cast::<__m256i>());
                _mm256_storeu_si256(p, _mm256_or_si256(x, y));
            }
            i += 4;
        }
        while i < short.len() {
            out[i] |= short[i];
            i += 1;
        }
        trim(&mut out);
        Nat { limbs: out }
    }
    pub fn xor(&self, o: &Nat) -> Nat {
        let (long, short) =
            if self.limbs.len() >= o.limbs.len() { (&self.limbs, &o.limbs) } else { (&o.limbs, &self.limbs) };
        if long.is_empty() {
            return Nat { limbs: Vec::new() };
        }
        let mut out = long.clone();
        // Use the common prefix only. The remainder of the longer operand is unchanged.
        let mut i = 0;
        while short.len() - i >= 4 {
            use std::arch::x86_64::*;
            // Both slices contain the next four limbs. No alignment is assumed.
            unsafe {
                let p = out.as_mut_ptr().add(i).cast::<__m256i>();
                let x = _mm256_loadu_si256(p);
                let y = _mm256_loadu_si256(short.as_ptr().add(i).cast::<__m256i>());
                _mm256_storeu_si256(p, _mm256_xor_si256(x, y));
            }
            i += 4;
        }
        while i < short.len() {
            out[i] ^= short[i];
            i += 1;
        }
        trim(&mut out);
        Nat { limbs: out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::process::{Command, Stdio};

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            // splitmix64
            self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^ (z >> 31)
        }
        fn below(&mut self, n: u64) -> u64 {
            if n == 0 {
                0
            } else {
                self.next() % n
            }
        }
    }

    fn hex_of(n: &Nat) -> String {
        if n.limbs.is_empty() {
            return "0".to_string();
        }
        let mut s = format!("{:x}", n.limbs[n.limbs.len() - 1]);
        for i in (0..n.limbs.len() - 1).rev() {
            s.push_str(&format!("{:016x}", n.limbs[i]));
        }
        s
    }

    fn rand_limb(rng: &mut Rng) -> u64 {
        match rng.below(20) {
            0 | 1 | 2 => u64::MAX,                        // all-ones limb
            3 | 4 => 0,                                   // zero limb
            5 => 1u64 << rng.below(64),                   // single bit
            6 => u64::MAX << rng.below(64),               // run of ones
            7 => (1u64 << rng.below(64)).wrapping_sub(1), // run of ones from the bottom
            _ => rng.next(),
        }
    }

    fn rand_nat(rng: &mut Rng, max_limbs: usize) -> Nat {
        let len = rng.below(max_limbs as u64 + 1) as usize;
        let mut limbs = Vec::with_capacity(len);
        for _ in 0..len {
            limbs.push(rand_limb(rng));
        }
        trim(&mut limbs);
        Nat { limbs }
    }

    fn rand_nat_exact(rng: &mut Rng, len: usize) -> Nat {
        let mut limbs = Vec::with_capacity(len);
        for _ in 0..len {
            limbs.push(rand_limb(rng));
        }
        // Make sure the top limb is nonzero so the size is what we asked for.
        if let Some(top) = limbs.last_mut() {
            if *top == 0 {
                *top = 1 | (rng.next() & u64::MAX);
            }
        }
        trim(&mut limbs);
        Nat { limbs }
    }

    fn edge_cases() -> Vec<Nat> {
        let mut v = vec![
            Nat::from_u64(0),
            Nat::from_u64(1),
            Nat::from_u64(2),
            Nat::from_u64(3),
            Nat::from_u64(10),
            Nat::from_u64(u64::MAX - 1),
            Nat::from_u64(u64::MAX),
        ];
        for &bits in &[63u64, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 511, 512, 513] {
            let n = Nat::from_u64(1).shl(bits);
            v.push(n.clone());
            v.push(n.sub(&Nat::from_u64(1)));
            v.push(n.add(&Nat::from_u64(1)));
        }
        for &limbs in &[2usize, 3, 4, 8, 31, 32, 33, 40, 64, 65] {
            let all_ones = Nat { limbs: vec![u64::MAX; limbs] };
            v.push(all_ones.clone());
            v.push(all_ones.add(&Nat::from_u64(1)));
            let mut alt = vec![0u64; limbs];
            for i in 0..limbs {
                alt[i] = if i % 2 == 0 { u64::MAX } else { 0 };
            }
            trim(&mut alt);
            v.push(Nat { limbs: alt });
        }
        v
    }

    /// One case: a, b, shift, pow exponent. Checks every operation against Python.
    fn emit_case(out: &mut impl Write, a: &Nat, b: &Nat, shift: u64, pexp: u32) {
        let (q, r) = a.div_mod(b);
        let add = a.add(b);
        let sub = a.sub(b);
        let mul = a.mul(b);
        let gcd = a.gcd(b);
        let and = a.and(b);
        let or = a.or(b);
        let xor = a.xor(b);
        let shl = a.shl(shift);
        let shr = a.shr(shift);
        let pow = a.pow(pexp);
        let cmp = match a.cmp(b) {
            std::cmp::Ordering::Less => -1i32,
            std::cmp::Ordering::Equal => 0,
            std::cmp::Ordering::Greater => 1,
        };
        let au = match a.to_u64() {
            Some(x) => format!("{}", x),
            None => "none".to_string(),
        };
        let bu = match b.to_u64() {
            Some(x) => format!("{}", x),
            None => "none".to_string(),
        };
        let dec_a = a.to_decimal();
        let dec_b = b.to_decimal();
        assert_eq!(Nat::from_decimal(&dec_a).unwrap(), *a, "from_decimal roundtrip");
        assert_eq!(Nat::from_decimal(&dec_b).unwrap(), *b, "from_decimal roundtrip");
        writeln!(
            out,
            "{} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {} {}",
            hex_of(a),
            hex_of(b),
            shift,
            pexp,
            hex_of(&add),
            hex_of(&sub),
            hex_of(&mul),
            hex_of(&q),
            hex_of(&r),
            hex_of(&gcd),
            hex_of(&and),
            hex_of(&or),
            hex_of(&xor),
            hex_of(&shl),
            hex_of(&shr),
            hex_of(&pow),
            dec_a,
            dec_b,
            a.bits(),
            b.bits(),
            cmp,
            au,
            bu,
            format!("{:x}", a.limbs.len()),
        )
        .unwrap();
    }

    const PY_CHECK: &str = r#"
import sys, math
sys.set_int_max_str_digits(0)
path = sys.argv[1]
n = 0
with open(path) as f:
    for line in f:
        p = line.split()
        if not p: continue
        n += 1
        a = int(p[0], 16); b = int(p[1], 16)
        shift = int(p[2]); pexp = int(p[3])
        add = int(p[4], 16); sub = int(p[5], 16); mul = int(p[6], 16)
        q = int(p[7], 16); r = int(p[8], 16); g = int(p[9], 16)
        an = int(p[10], 16); orr = int(p[11], 16); xo = int(p[12], 16)
        shl = int(p[13], 16); shr = int(p[14], 16); pw = int(p[15], 16)
        dec_a = p[16]; dec_b = p[17]
        bits_a = int(p[18]); bits_b = int(p[19]); cmp = int(p[20])
        au = p[21]; bu = p[22]
        if add != a + b: sys.exit(f"add mismatch case {n}: {a:x} + {b:x}")
        if sub != max(a - b, 0): sys.exit(f"sub mismatch case {n}: {a:x} - {b:x}")
        if mul != a * b: sys.exit(f"mul mismatch case {n}: {a:x} * {b:x}")
        if b == 0:
            eq, er = 0, a
        else:
            eq, er = divmod(a, b)
        if q != eq or r != er: sys.exit(f"divmod mismatch case {n}: {a:x} / {b:x} got q={q:x} r={r:x} want q={eq:x} r={er:x}")
        if g != math.gcd(a, b): sys.exit(f"gcd mismatch case {n}: {a:x} {b:x} got {g:x} want {math.gcd(a,b):x}")
        if an != (a & b): sys.exit(f"and mismatch case {n}")
        if orr != (a | b): sys.exit(f"or mismatch case {n}")
        if xo != (a ^ b): sys.exit(f"xor mismatch case {n}")
        if shl != (a << shift): sys.exit(f"shl mismatch case {n} shift {shift}")
        if shr != (a >> shift): sys.exit(f"shr mismatch case {n} shift {shift}")
        if pw != pow(a, pexp): sys.exit(f"pow mismatch case {n}: {a:x} ** {pexp}")
        if dec_a != str(a): sys.exit(f"to_decimal mismatch case {n}: {a:x} got {dec_a[:40]} want {str(a)[:40]}")
        if dec_b != str(b): sys.exit(f"to_decimal mismatch case {n}: {b:x} got {dec_b[:40]} want {str(b)[:40]}")
        if bits_a != a.bit_length(): sys.exit(f"bits mismatch case {n}: {a:x}")
        if bits_b != b.bit_length(): sys.exit(f"bits mismatch case {n}: {b:x}")
        want_cmp = (a > b) - (a < b)
        if cmp != want_cmp: sys.exit(f"cmp mismatch case {n}")
        want_au = str(a) if a < (1 << 64) else "none"
        want_bu = str(b) if b < (1 << 64) else "none"
        if au != want_au: sys.exit(f"to_u64 mismatch case {n} a: got {au} want {want_au}")
        if bu != want_bu: sys.exit(f"to_u64 mismatch case {n} b: got {bu} want {want_bu}")
print("OK", n)
"#;

    fn check_with_python(cases: &[(Nat, Nat, u64, u32)], tag: &str) {
        let dir = std::env::var("TMPDIR").unwrap_or_else(|_| "/tmp".to_string());
        let path = format!("{}/nat_cases_{}_{}.txt", dir, std::process::id(), tag);
        {
            let f = std::fs::File::create(&path).unwrap();
            let mut w = std::io::BufWriter::new(f);
            for (a, b, shift, pexp) in cases {
                emit_case(&mut w, a, b, *shift, *pexp);
            }
            w.flush().unwrap();
        }
        let child = Command::new("python3")
            .arg("-c")
            .arg(PY_CHECK)
            .arg(&path)
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("python3");
        let out = child.wait_with_output().unwrap();
        let _ = std::fs::remove_file(&path);
        if !out.status.success() {
            panic!(
                "python check failed ({}): {}\n{}",
                tag,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let s = String::from_utf8_lossy(&out.stdout);
        assert!(s.trim().starts_with("OK"), "unexpected python output: {}", s);
    }

    #[test]
    fn decimal_and_small_cases() {
        assert_eq!(Nat::from_decimal("0").unwrap(), Nat::from_u64(0));
        assert_eq!(Nat::from_decimal("1").unwrap(), Nat::from_u64(1));
        assert_eq!(Nat::from_decimal("18446744073709551615").unwrap(), Nat::from_u64(u64::MAX));
        assert_eq!(Nat::from_decimal("18446744073709551616").unwrap(), Nat::from_u64(1).shl(64));
        assert_eq!(Nat::from_decimal("10000000000000000000").unwrap().to_decimal(), "10000000000000000000");
        assert_eq!(
            Nat::from_decimal("99999999999999999999999999999999999999").unwrap().to_decimal(),
            "99999999999999999999999999999999999999"
        );
        for bad in ["", "00", "01", "0123", "-1", "+1", " 1", "1 ", "12a", "a", "1_000", "\n1"] {
            assert!(Nat::from_decimal(bad).is_none(), "should reject {:?}", bad);
        }
        assert_eq!(Nat::from_u64(0).to_decimal(), "0");
        assert_eq!(Nat::from_u64(0).bits(), 0);
        assert_eq!(Nat::from_u64(1).bits(), 1);
        assert_eq!(Nat::from_u64(u64::MAX).bits(), 64);
        assert_eq!(Nat::from_u64(0).to_u64(), Some(0));
        assert_eq!(Nat::from_u64(u64::MAX).to_u64(), Some(u64::MAX));
        assert_eq!(Nat::from_u64(1).shl(64).to_u64(), None);
        assert_eq!(Nat::from_u64(0).pow(0), Nat::from_u64(1));
        assert_eq!(Nat::from_u64(0).pow(5), Nat::from_u64(0));
        assert_eq!(Nat::from_u64(2).pow(10), Nat::from_u64(1024));
        // div by zero
        let x = Nat::from_u64(12345);
        let (q, r) = x.div_mod(&Nat::from_u64(0));
        assert!(q.is_zero());
        assert_eq!(r, x);
        // sub underflow
        assert!(Nat::from_u64(3).sub(&Nat::from_u64(5)).is_zero());
        // shifts by 0 and huge
        let y = Nat::from_u64(0xdeadbeef);
        assert_eq!(y.shl(0), y);
        assert_eq!(y.shr(0), y);
        assert!(y.shr(1000).is_zero());
        assert_eq!(y.shl(64), Nat::from_u64(0xdeadbeef).mul(&Nat::from_u64(1).shl(64)));
        // decimal roundtrip on a big value
        let big = Nat::from_u64(0x123456789abcdef0).mul(&Nat::from_u64(0xfedcba9876543210)).pow(5);
        let s = big.to_decimal();
        assert_eq!(Nat::from_decimal(&s).unwrap(), big);
    }

    #[test]
    fn edge_cases_against_python() {
        let e = edge_cases();
        let mut cases = Vec::new();
        for a in &e {
            for b in &e {
                let bits = a.bits();
                let shift = if bits == 0 { 0 } else { (a.limbs.len() as u64 * 64).min(200) };
                cases.push((a.clone(), b.clone(), shift, 2));
            }
        }
        // also shifts around limb boundaries
        for a in &e {
            for &s in &[0u64, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193] {
                cases.push((a.clone(), Nat::from_u64(7), s, 1));
            }
        }
        check_with_python(&cases, "edge");
    }

    #[test]
    fn random_small_against_python() {
        let mut rng = Rng(0x1234_5678_9abc_def0);
        let total = 200_000usize;
        let chunk = 2000usize;
        let mut done = 0usize;
        while done < total {
            let n = chunk.min(total - done);
            let mut cases = Vec::with_capacity(n);
            for _ in 0..n {
                let a = rand_nat(&mut rng, 40);
                let mut b = rand_nat(&mut rng, 40);
                // Occasionally force equal sizes or a < b or b = 0 or one-limb.
                match rng.below(16) {
                    0 => b = a.clone(),
                    1 => b = Nat::from_u64(rand_limb(&mut rng)),
                    2 => b = Nat::from_u64(0),
                    3 => {
                        if a.limbs.len() > 1 {
                            b = a.shr(64 * rng.below(a.limbs.len() as u64));
                        }
                    }
                    4 => {
                        // make b share the top limb with a (near-equal sizes, stresses qhat)
                        if !a.limbs.is_empty() && !b.limbs.is_empty() {
                            let l = b.limbs.len();
                            let al = a.limbs.len();
                            if l < al {
                                b = b.shl(64 * (al - l) as u64);
                            }
                        }
                    }
                    _ => {}
                }
                let shift = rng.below(a.bits() + 130);
                let pexp = rng.below(9) as u32;
                cases.push((a, b, shift, pexp));
            }
            check_with_python(&cases, "small");
            done += n;
        }
    }

    #[test]
    fn random_large_against_python() {
        let mut rng = Rng(0xfedc_ba98_7654_3210);
        let total = 200usize;
        let chunk = 8usize;
        let mut done = 0usize;
        while done < total {
            let n = chunk.min(total - done);
            let mut cases = Vec::with_capacity(n);
            for _ in 0..n {
                let alen = 1000 + rng.below(9001) as usize;
                let blen = match rng.below(10) {
                    0..=5 => 1000 + rng.below(alen as u64 - 999) as usize,
                    6..=7 => 1 + rng.below(64) as usize,
                    _ => 65 + rng.below(935) as usize,
                };
                let a = rand_nat_exact(&mut rng, alen);
                let b = rand_nat_exact(&mut rng, blen);
                let shift = rng.below(a.bits() + 130);
                let pexp = rng.below(3) as u32;
                cases.push((a, b, shift, pexp));
            }
            check_with_python(&cases, "large");
            done += n;
        }
    }
}

#[test]
fn limb_boundaries_match_scalar() {
    let make = |n: usize, seed: u64| Nat {
        limbs: (0..n).map(|i| seed.rotate_left(i as u32) | 1).collect(),
    };
    for n in 0..=65 {
        let a = make(n, 0x8192_a3b4_c5d6_e7f8);
        let expected = a.limbs.iter().fold(n as u64, |h, &x| unsafe {
            std::arch::x86_64::_mm_crc32_u64(h, x)
        });
        assert_eq!(a.literal_digest(), expected);
        for m in 0..=65 {
            let b = make(m, 0x1010_ffa0_344a_bc3a);
            for (lhs, rhs) in [(&a, &b), (&a, &a)] {
                let mut or = Vec::new();
                let mut xor = Vec::new();
                for i in 0..lhs.limbs.len().max(rhs.limbs.len()) {
                    let x = lhs.limbs.get(i).copied().unwrap_or(0);
                    let y = rhs.limbs.get(i).copied().unwrap_or(0);
                    or.push(x | y);
                    xor.push(x ^ y);
                }
                trim(&mut or);
                trim(&mut xor);
                assert_eq!(lhs.or(rhs).limbs, or);
                assert_eq!(lhs.xor(rhs).limbs, xor);
            }
        }
    }
}

#[test]
fn kernel_power_limits() {
    let n = Nat::from_u64;
    let max = u32::MAX as u64;
    for base in [0, 1] {
        assert_eq!(n(base).kernel_pow(&n(0)), Some(n(1)));
        for e in [1, 1 << 24, (1 << 24) + 1, max] {
            assert_eq!(n(base).kernel_pow(&n(e)), Some(n(base)));
        }
        assert_eq!(n(base).kernel_pow(&n(max + 1)), None);
        assert_eq!(n(base).kernel_pow(&n(1).shl(64)), None);
    }
    assert_eq!(n(2).kernel_pow(&n(10)), Some(n(1024)));
    assert_eq!(n(2).kernel_pow(&n((1 << 24) + 1)), None);
}
