package janus

import (
	"encoding/binary"
	"os"
	"runtime"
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
	if d := DarwinThunkCount(); d < 60 {
		t.Fatalf("expected >= 60 Darwin thunks, got %d", d)
	}
	if s := SysvThunkCount(); s < 81 {
		t.Fatalf("expected >= 81 SysV thunks, got %d", s)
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

// buildSyntheticMachO64WithDarwinStubs constructs a self-contained 64-bit ARM64 Mach-O
// image with LC_SEGMENT_64 (__TEXT + __stubs), LC_MAIN, LC_SYMTAB, and LC_DYSYMTAB.
// Its entry function invokes _malloc, _memcpy, _strlcpy, _strlen, and _free and returns 42.
func buildSyntheticMachO64WithDarwinStubs() []byte {
	const (
		mhMagic64      uint32 = 0xFEEDFACF
		cpuTypeArm64   uint32 = 0x0100000C
		lcSegment64    uint32 = 0x19
		lcSymtab       uint32 = 0x02
		lcDysymtab     uint32 = 0x0B
		lcMain         uint32 = 0x80000028
		sSymbolStubs   uint32 = 0x08
		segCmdSize     uint32 = 72 + 80
		sizeofCmds     uint32 = segCmdSize + 24 + 24 + 80
		symoff                = 0x600
		stroff                = 0x680
		indoff                = 0x700
		textBase       uint64 = 0x100000000
	)
	buf := make([]byte, 4096)
	binary.LittleEndian.PutUint32(buf[0:], mhMagic64)
	binary.LittleEndian.PutUint32(buf[4:], cpuTypeArm64)
	binary.LittleEndian.PutUint32(buf[16:], 4)
	binary.LittleEndian.PutUint32(buf[20:], sizeofCmds)

	// Cmd 1: LC_SEGMENT_64 (__TEXT) + __stubs section
	off := 32
	binary.LittleEndian.PutUint32(buf[off:], lcSegment64)
	binary.LittleEndian.PutUint32(buf[off+4:], segCmdSize)
	copy(buf[off+8:], "__TEXT")
	binary.LittleEndian.PutUint64(buf[off+24:], textBase)
	binary.LittleEndian.PutUint64(buf[off+32:], 0x1000)
	binary.LittleEndian.PutUint64(buf[off+48:], 0x1000)
	binary.LittleEndian.PutUint32(buf[off+64:], 1) // nsects

	so := off + 72
	copy(buf[so:], "__stubs")
	copy(buf[so+16:], "__TEXT")
	binary.LittleEndian.PutUint64(buf[so+32:], textBase+0x300)
	binary.LittleEndian.PutUint64(buf[so+40:], 60) // 5 * 12B
	binary.LittleEndian.PutUint32(buf[so+48:], 0x300)
	binary.LittleEndian.PutUint32(buf[so+64:], sSymbolStubs)
	binary.LittleEndian.PutUint32(buf[so+68:], 0)
	binary.LittleEndian.PutUint32(buf[so+72:], 12)
	off += int(segCmdSize)

	// Cmd 2: LC_MAIN (entryoff = 0x200)
	binary.LittleEndian.PutUint32(buf[off:], lcMain)
	binary.LittleEndian.PutUint32(buf[off+4:], 24)
	binary.LittleEndian.PutUint64(buf[off+8:], 0x200)
	off += 24

	// Symbols & strtab
	names := []string{"_malloc", "_memcpy", "_strlcpy", "_strlen", "_free"}
	strtab := []byte{0}
	for i, name := range names {
		strx := uint32(len(strtab))
		strtab = append(strtab, []byte(name)...)
		strtab = append(strtab, 0)
		no := symoff + i*16
		binary.LittleEndian.PutUint32(buf[no:], strx)
		buf[no+4] = 0x01 // N_EXT | N_UNDF
		binary.LittleEndian.PutUint32(buf[indoff+i*4:], uint32(i))
	}
	copy(buf[stroff:], strtab)

	// Cmd 3: LC_SYMTAB
	binary.LittleEndian.PutUint32(buf[off:], lcSymtab)
	binary.LittleEndian.PutUint32(buf[off+4:], 24)
	binary.LittleEndian.PutUint32(buf[off+8:], symoff)
	binary.LittleEndian.PutUint32(buf[off+12:], uint32(len(names)))
	binary.LittleEndian.PutUint32(buf[off+16:], stroff)
	binary.LittleEndian.PutUint32(buf[off+20:], uint32(len(strtab)))
	off += 24

	// Cmd 4: LC_DYSYMTAB
	binary.LittleEndian.PutUint32(buf[off:], lcDysymtab)
	binary.LittleEndian.PutUint32(buf[off+4:], 80)
	binary.LittleEndian.PutUint32(buf[off+56:], indoff)
	binary.LittleEndian.PutUint32(buf[off+60:], uint32(len(names)))

	// Entry @ 0x200 (assembled via llvm-mc):
	//   buf1 = malloc(64); memcpy(buf1, "Hello, Mach-O!", 15);
	//   buf2 = malloc(64); n1 = strlcpy(buf2, buf1, 64); n2 = strlen(buf2);
	//   free(buf2); free(buf1); return n1 + n2 + 14;  // 42
	entry := []uint32{
		0xA9BE7BFD, 0x910003FD, 0xD2800800, 0x9400003D,
		0xAA0003F3, 0x10000F61, 0xD28001E2, 0x9400003C,
		0xD2800800, 0x94000037, 0xAA0003F4, 0xAA1303E1,
		0xD2800802, 0x94000039, 0xAA0003F5, 0xAA1403E0,
		0x94000039, 0x8B0002B5, 0xAA1403E0, 0x94000039,
		0xAA1303E0, 0x94000037, 0x91003AA0, 0xA8C27BFD,
		0xD65F03C0,
	}
	for i, w := range entry {
		binary.LittleEndian.PutUint32(buf[0x200+i*4:], w)
	}
	for i := 0; i < 5; i++ {
		s := 0x300 + i*12
		binary.LittleEndian.PutUint32(buf[s:], 0xD65F03C0)
		binary.LittleEndian.PutUint32(buf[s+4:], 0xD503201F)
		binary.LittleEndian.PutUint32(buf[s+8:], 0xD503201F)
	}
	copy(buf[0x400:], "Hello, Mach-O!\x00")
	return buf
}

func TestRunMachOArm64BytesWithDarwinThunks(t *testing.T) {
	macho := buildSyntheticMachO64WithDarwinStubs()
	rc, err := RunMachOArm64Bytes(macho)
	if err != nil {
		t.Fatalf("RunMachOArm64Bytes failed: %v", err)
	}
	if rc != 42 {
		t.Fatalf("expected exit code 42, got %d", rc)
	}
	t.Logf("[%s/%s] RunMachOArm64BytesWithDarwinThunks PASS: rc=%d", runtime.GOOS, runtime.GOARCH, rc)
}

func TestX64RuntimeNativeExec(t *testing.T) {
	if runtime.GOARCH != "amd64" {
		t.Skipf("native x86_64 execution requires amd64 host (got %s)", runtime.GOARCH)
	}
	hostABI := HostABISysV
	if runtime.GOOS == "windows" {
		hostABI = HostABIWin64
	}
	rt, err := NewX64Runtime(true, true, false, hostABI)
	if err != nil {
		t.Fatalf("NewX64Runtime failed: %v", err)
	}
	defer rt.Close()

	// 0x50000: bl +12 (to 0x5000C); add x0, x0, #1; ret; add x0, x0, #7; ret
	guest := wordsToBytes([]uint32{
		0x94000003,
		0x91000400,
		0xD65F03C0,
		0x91001C00,
		0xD65F03C0,
	})
	cpu := NewState(0x50000)
	defer cpu.Close()
	cpu.SetArm64Reg(0, 34)
	cpu.SetArm64Reg(30, 0xDEAD000000000000)
	if err := rt.RunArm64Native(guest, 0x50000, cpu); err != nil {
		t.Fatalf("RunArm64Native failed: %v", err)
	}
	if got := cpu.Arm64Reg(0); got != 42 {
		t.Fatalf("expected x0=42 (34+7+1), got %d", got)
	}
	st, err := rt.Stats()
	if err != nil {
		t.Fatalf("Stats failed: %v", err)
	}
	t.Logf("[%s/%s] TestX64RuntimeNativeExec PASS: x0=%d regions=%d direct_patches=%d",
		runtime.GOOS, runtime.GOARCH, cpu.Arm64Reg(0), st.Regions, st.DirectPatches)
}
