package janus

import (
	"encoding/binary"
	"os"
	"testing"
	"unsafe"
)

func wordsToBytes(words []uint32) []byte {
	out := make([]byte, len(words)*4)
	for i, w := range words {
		binary.LittleEndian.PutUint32(out[i*4:], w)
	}
	return out
}

func TestABIv3AndThunks(t *testing.T) {
	if got := ABIVersion(); got != 3 {
		t.Fatalf("expected ABI v3, got %d", got)
	}
	if d := DarwinThunkCount(); d < 45 {
		t.Fatalf("expected >= 45 Darwin thunks, got %d", d)
	}
	if s := SysvThunkCount(); s < 75 {
		t.Fatalf("expected >= 75 SysV thunks, got %d", s)
	}
}

func TestCompileArm64ToX86_64Win64(t *testing.T) {
	eng := NewEngine(true, true, false)
	defer eng.Close()

	guest := wordsToBytes([]uint32{
		0xD503237F, // pacibsp
		0x8B010000, // add x0, x0, x1
		0xD65F03C0, // ret
	})
	sl, err := eng.CompileArm64ToX86_64(guest, 0x10000, 0x10000, HostABIWin64)
	if err != nil {
		t.Fatalf("compile failed: %v", err)
	}
	if len(sl.Code) == 0 || sl.BodyEntryOffset <= 0 {
		t.Fatalf("unexpected slice: len=%d body_off=%d", len(sl.Code), sl.BodyEntryOffset)
	}
}

func TestX64RuntimeLinkAndPicHelpers(t *testing.T) {
	rt, err := NewX64Runtime(true, true, false, HostABIWin64)
	if err != nil {
		t.Fatalf("runtime new failed: %v", err)
	}
	defer rt.Close()

	guest := wordsToBytes([]uint32{
		0x94000003, // bl +12
		0x91000400, // add x0, x0, #1
		0xD65F03C0, // ret
		0x91001C00, // add x0, x0, #7
		0xD65F03C0, // ret
	})
	hostPtr, err := rt.CompileAndLink(guest, 0x50000, 0x50000)
	if err != nil || hostPtr == nil {
		t.Fatalf("compile_and_link failed: ptr=%v err=%v", hostPtr, err)
	}
	if rt.IbcPtr() == nil {
		t.Fatalf("expected non-nil IBC pointer")
	}
	st, err := rt.Stats()
	if err != nil {
		t.Fatalf("stats failed: %v", err)
	}
	if st.Regions < 1 {
		t.Fatalf("expected >= 1 compiled region, got %+v", st)
	}

	var slot [19]byte
	if err := PatchX64PicSkipSlot(unsafe.Pointer(&slot[0])); err != nil {
		t.Fatalf("skip slot failed: %v", err)
	}
	if slot[0] != 0xEB || slot[1] != 0x11 {
		t.Fatalf("unexpected skip slot header: %x %x", slot[0], slot[1])
	}

	cpu := NewState(0x50000)
	defer cpu.Close()
	cpu.SetArm64Reg(0, 1234)
	if got := cpu.Arm64Reg(0); got != 1234 {
		t.Fatalf("reg mismatch: %d", got)
	}
}

func TestRunMachOArm64File(t *testing.T) {
	path := "../../../target/real_c_native"
	if _, err := os.Stat(path); err != nil {
		t.Skipf("real_c_native not present: %v", err)
	}
	rc, err := RunMachOArm64File(path)
	if err != nil {
		t.Fatalf("RunMachOArm64File failed: %v", err)
	}
	if rc != 0 {
		t.Fatalf("expected exit code 0, got %d", rc)
	}
}
