// Package a2x provides idiomatic Go/CGo bindings for liba2x_ffi (C ABI v3),
// enabling Windows x64 (`reimsgo`), Linux x64, and macOS hosts to drive the
// a2x bidirectional binary translator, 2-slot PIC patching, and .a2xbin v2 bundles.
package a2x

/*
#cgo CFLAGS: -I${SRCDIR}/../../../crates/a2x-ffi/include
#cgo darwin LDFLAGS: -L${SRCDIR}/../../../target/release -la2x_ffi -Wl,-rpath,${SRCDIR}/../../../target/release
#cgo linux LDFLAGS: -L${SRCDIR}/../../../target/release -la2x_ffi -Wl,-rpath,${SRCDIR}/../../../target/release -ldl -lm -lpthread
#cgo windows LDFLAGS: -L${SRCDIR}/../../../target/release -la2x_ffi -lws2_32 -luserenv -lbcrypt
#include "a2x.h"
#include <stdlib.h>
*/
import "C"
import (
	"fmt"
	"unsafe"
)

const (
	ABIVersionConst = uint32(C.A2X_ABI_VERSION)

	HostABISysV  = uint32(C.A2X_HOST_ABI_SYSV)
	HostABIWin64 = uint32(C.A2X_HOST_ABI_WIN64)

	ExitReturn  = uint32(C.A2X_EXIT_RETURN)
	ExitSyscall = uint32(C.A2X_EXIT_SYSCALL)
	ExitInt     = uint32(C.A2X_EXIT_INT)
	ExitHalt    = uint32(C.A2X_EXIT_HALT)
	ExitUnimpl  = uint32(C.A2X_EXIT_UNIMPL)
	ExitBranch  = uint32(C.A2X_EXIT_BRANCH)
	ExitPicMiss = uint32(C.A2X_EXIT_PIC_MISS)
)

type CompiledSlice struct {
	Code            []byte
	BodyEntryOffset int
	PatchSiteCount  int
	PicSiteCount    int
}

type RuntimeStats struct {
	Regions         int
	JitCompiles     int
	DirectPatches   int
	PicPatches      int
	NativeThunkHits int
}

func ABIVersion() uint32   { return uint32(C.a2x_abi_version()) }
func HostCapsMask() uint32 { return uint32(C.a2x_host_caps_mask()) }
func DarwinThunkCount() int {
	return int(C.a2x_darwin_thunk_count())
}
func SysvThunkCount() int {
	return int(C.a2x_sysv_thunk_count())
}

type Engine struct {
	ptr *C.A2xEngine
}

func NewEngine(enableDFE, enableIBC, enableSched bool) *Engine {
	return &Engine{
		ptr: C.a2x_engine_new(boolU32(enableDFE), boolU32(enableIBC), boolU32(enableSched)),
	}
}

func (e *Engine) Close() {
	if e != nil && e.ptr != nil {
		C.a2x_engine_free(e.ptr)
		e.ptr = nil
	}
}

func (e *Engine) CompileArm64ToX86_64(guest []byte, baseVA, entryVA uint64, hostABI uint32) (CompiledSlice, error) {
	if e == nil || e.ptr == nil {
		return CompiledSlice{}, fmt.Errorf("a2x: engine is closed")
	}
	if len(guest) == 0 {
		return CompiledSlice{}, fmt.Errorf("a2x: empty guest buffer")
	}
	var out C.A2xCompiledSlice
	rc := C.a2x_compile_arm64_to_x86_64(
		e.ptr,
		(*C.uint8_t)(unsafe.Pointer(&guest[0])),
		C.size_t(len(guest)),
		C.uint64_t(baseVA),
		C.uint64_t(entryVA),
		C.uint32_t(hostABI),
		&out,
	)
	if rc != 0 {
		return CompiledSlice{}, fmt.Errorf("a2x_compile_arm64_to_x86_64 failed: rc=%d", int(rc))
	}
	defer C.a2x_code_free(out.ptr, out.len)
	copied := C.GoBytes(unsafe.Pointer(out.ptr), C.int(out.len))
	return CompiledSlice{
		Code:            copied,
		BodyEntryOffset: int(out.body_entry_offset),
		PatchSiteCount:  int(out.patch_site_count),
		PicSiteCount:    int(out.pic_site_count),
	}, nil
}

type CpuState struct {
	ptr *C.A2xCpuState
}

func NewState(entryVA uint64) *CpuState {
	return &CpuState{ptr: C.a2x_state_new(C.uint64_t(entryVA))}
}

func (s *CpuState) Close() {
	if s != nil && s.ptr != nil {
		C.a2x_state_free(s.ptr)
		s.ptr = nil
	}
}

func (s *CpuState) SetArm64Reg(reg uint8, val uint64) {
	C.a2x_state_set_arm64_reg(s.ptr, C.uint8_t(reg), C.uint64_t(val))
}

func (s *CpuState) Arm64Reg(reg uint8) uint64 {
	return uint64(C.a2x_state_get_arm64_reg(s.ptr, C.uint8_t(reg)))
}

func (s *CpuState) SetTpidrroEl0(val uint64) {
	C.a2x_state_set_tpidrro_el0(s.ptr, C.uint64_t(val))
}

func (s *CpuState) Rip() uint64 {
	return uint64(C.a2x_state_get_rip(s.ptr))
}

func (s *CpuState) ExitReason() uint32 {
	return uint32(C.a2x_state_get_exit_reason(s.ptr))
}

func (s *CpuState) PicSitePtr() uint64 {
	return uint64(C.a2x_state_get_pic_site_ptr(s.ptr))
}

type X64Runtime struct {
	ptr *C.A2xX64Runtime
}

func NewX64Runtime(enableDFE, enableIBC, enableSched bool, hostABI uint32) (*X64Runtime, error) {
	p := C.a2x_x64_runtime_new(
		boolU32(enableDFE),
		boolU32(enableIBC),
		boolU32(enableSched),
		C.uint32_t(hostABI),
	)
	if p == nil {
		return nil, fmt.Errorf("a2x_x64_runtime_new failed")
	}
	return &X64Runtime{ptr: p}, nil
}

func (r *X64Runtime) Close() {
	if r != nil && r.ptr != nil {
		C.a2x_x64_runtime_free(r.ptr)
		r.ptr = nil
	}
}

func (r *X64Runtime) CompileAndLink(guest []byte, baseVA, entryVA uint64) (unsafe.Pointer, error) {
	var hostPtr *C.uint8_t
	rc := C.a2x_x64_runtime_compile_and_link(
		r.ptr,
		(*C.uint8_t)(unsafe.Pointer(&guest[0])),
		C.size_t(len(guest)),
		C.uint64_t(baseVA),
		C.uint64_t(entryVA),
		&hostPtr,
	)
	if rc != 0 {
		return nil, fmt.Errorf("a2x_x64_runtime_compile_and_link failed: rc=%d", int(rc))
	}
	return unsafe.Pointer(hostPtr), nil
}

func (r *X64Runtime) PreloadBundle(bundle []byte, expectedBaseVA uint64, image []byte) (int, error) {
	rc := C.a2x_x64_runtime_preload_bundle(
		r.ptr,
		(*C.uint8_t)(unsafe.Pointer(&bundle[0])),
		C.size_t(len(bundle)),
		C.uint64_t(expectedBaseVA),
		(*C.uint8_t)(unsafe.Pointer(&image[0])),
		C.size_t(len(image)),
	)
	if rc < 0 {
		return 0, fmt.Errorf("a2x_x64_runtime_preload_bundle failed: rc=%d", int(rc))
	}
	return int(rc), nil
}

func (r *X64Runtime) HandlePicMiss(guest []byte, baseVA uint64, st *CpuState) (bool, error) {
	rc := C.a2x_x64_runtime_handle_pic_miss(
		r.ptr,
		(*C.uint8_t)(unsafe.Pointer(&guest[0])),
		C.size_t(len(guest)),
		C.uint64_t(baseVA),
		st.ptr,
	)
	if rc < 0 {
		return false, fmt.Errorf("a2x_x64_runtime_handle_pic_miss failed: rc=%d", int(rc))
	}
	return rc == 1, nil
}

func (r *X64Runtime) IbcPtr() unsafe.Pointer {
	return unsafe.Pointer(C.a2x_x64_runtime_ibc_ptr(r.ptr))
}

func (r *X64Runtime) Stats() (RuntimeStats, error) {
	var cs C.A2xRuntimeStats
	rc := C.a2x_x64_runtime_stats(r.ptr, &cs)
	if rc != 0 {
		return RuntimeStats{}, fmt.Errorf("a2x_x64_runtime_stats failed: rc=%d", int(rc))
	}
	return RuntimeStats{
		Regions:         int(cs.regions),
		JitCompiles:     int(cs.jit_compiles),
		DirectPatches:   int(cs.direct_patches),
		PicPatches:      int(cs.pic_patches),
		NativeThunkHits: int(cs.native_thunk_hits),
	}, nil
}

func PatchX64PicSlot(slotPtr unsafe.Pointer, guestVA uint64, targetBody unsafe.Pointer) error {
	rc := C.a2x_patch_x64_pic_slot(
		(*C.uint8_t)(slotPtr),
		C.uint64_t(guestVA),
		(*C.uint8_t)(targetBody),
	)
	if rc != 0 {
		return fmt.Errorf("a2x_patch_x64_pic_slot failed: rc=%d", int(rc))
	}
	return nil
}

func PatchX64PicSkipSlot(slotPtr unsafe.Pointer) error {
	rc := C.a2x_patch_x64_pic_skip_slot((*C.uint8_t)(slotPtr))
	if rc != 0 {
		return fmt.Errorf("a2x_patch_x64_pic_skip_slot failed: rc=%d", int(rc))
	}
	return nil
}

func RunMachOArm64Bytes(data []byte) (uint64, error) {
	var exitCode C.uint64_t
	rc := C.a2x_run_macho_arm64_bytes(
		(*C.uint8_t)(unsafe.Pointer(&data[0])),
		C.size_t(len(data)),
		&exitCode,
	)
	if rc != 0 {
		return 0, fmt.Errorf("a2x_run_macho_arm64_bytes failed: rc=%d", int(rc))
	}
	return uint64(exitCode), nil
}

func RunMachOArm64File(path string) (uint64, error) {
	var exitCode C.uint64_t
	pb := []byte(path)
	rc := C.a2x_run_macho_arm64_file(
		(*C.uint8_t)(unsafe.Pointer(&pb[0])),
		C.size_t(len(pb)),
		&exitCode,
	)
	if rc != 0 {
		return 0, fmt.Errorf("a2x_run_macho_arm64_file failed: rc=%d", int(rc))
	}
	return uint64(exitCode), nil
}

func boolU32(b bool) C.uint32_t {
	if b {
		return 1
	}
	return 0
}
